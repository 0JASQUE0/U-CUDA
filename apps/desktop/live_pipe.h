#pragma once
#ifdef _WIN32
#include <windows.h>
#include <sddl.h>
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

// The optional endpoint belongs to this GUI thread. There is no listener thread,
// shared object graph, network transport, command interpreter or file inbox.
namespace ucuda_live {
using Fields = std::map<std::string, std::string>;

inline std::string quote(const std::string& value) {
    std::string out = "\"";
    for (unsigned char c : value) {
        if (c == '"' || c == '\\') out += '\\';
        if (c < 32) {
            char esc[7];
            std::snprintf(esc, sizeof esc, "\\u%04x", (unsigned)c);
            out += esc;
        } else out += (char)c;
    }
    return out + '"';
}

inline std::string error(const std::string& message) {
    return "{\"error\":" + quote(message) + "}";
}

inline std::string field(const Fields& f, const std::string& key, const std::string& def = "") {
    auto it = f.find(key);
    return it == f.end() ? def : it->second;
}

// One UTF-8 message per pipe connection. The first line is an action, all other
// lines are unique key=value pairs. Never unescape a newline into another field.
inline Fields decode(const std::string& data, std::string& action) {
    if (data.empty() || !MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, data.data(), (int)data.size(), nullptr, 0)
        || data.find_first_of("\0\r", 0, 2) != std::string::npos)
        throw std::runtime_error("Invalid UTF-8 request");
    Fields fields;
    size_t i = data.find('\n');
    action = data.substr(0, i);
    while (i != std::string::npos) {
        size_t start = i + 1;
        i = data.find('\n', start);
        auto line = data.substr(start, i - start);
        auto eq = line.find('=');
        if (!eq || eq == std::string::npos || eq > 128 || line.size() > 4096 ||
            fields.size() >= 128 || !fields.emplace(line.substr(0, eq), line.substr(eq+1)).second)
            throw std::runtime_error("Invalid, oversized or duplicate field");
    }
    return fields;
}

class Pipe {
    HANDLE h_ = INVALID_HANDLE_VALUE;
    enum class State { waiting, reading, processing, sent } state_ = State::waiting;
    ULONGLONG since_ = 0;
    void reset() {
        DisconnectNamedPipe(h_);
        state_ = State::waiting;
    }
public:
    const std::string instance;
    Pipe() : instance(std::to_string(GetCurrentProcessId()) + "-" + std::to_string(GetTickCount64())) {}
    Pipe(const Pipe&) = delete;
    Pipe& operator=(const Pipe&) = delete;
    ~Pipe() { stop(); }
    bool enabled() const { return h_ != INVALID_HANDLE_VALUE; }
    void stop() {
        if (!enabled()) return;
        reset();
        CloseHandle(h_);
        h_ = INVALID_HANDLE_VALUE;
    }
    bool start() {
        if (enabled()) return true;
        // An explicit DACL with the desktop user's SID only. Fail closed if
        // the descriptor cannot be prepared. Reject remote SMB pipe clients.
        HANDLE token = nullptr;
        if (!OpenProcessToken(GetCurrentProcess(), TOKEN_QUERY, &token)) return false;
        DWORD bytes = 0;
        GetTokenInformation(token, TokenUser, nullptr, 0, &bytes);
        std::vector<unsigned char> info(bytes);
        BOOL ok = GetTokenInformation(token, TokenUser, info.data(), bytes, &bytes);
        CloseHandle(token);
        LPWSTR sid = nullptr;
        if (!ok || !ConvertSidToStringSidW(reinterpret_cast<TOKEN_USER*>(info.data())->User.Sid, &sid))
            return false;
        std::wstring acl = std::wstring(L"D:P(A;;GA;;;") + sid + L")";
        LocalFree(sid);
        PSECURITY_DESCRIPTOR sd = nullptr;
        if (!ConvertStringSecurityDescriptorToSecurityDescriptorW(acl.c_str(), SDDL_REVISION_1, &sd, nullptr))
            return false;
        SECURITY_ATTRIBUTES sa = {sizeof(sa), sd, FALSE};
        h_ = CreateNamedPipeA(("\\\\.\\pipe\\UCudaLive-" + instance).c_str(),
             PIPE_ACCESS_DUPLEX | FILE_FLAG_FIRST_PIPE_INSTANCE,
             PIPE_TYPE_MESSAGE | PIPE_READMODE_MESSAGE | PIPE_NOWAIT | PIPE_REJECT_REMOTE_CLIENTS,
             1, 262144, 65536, 0, &sa);
        LocalFree(sd);
        return enabled();
    }
    void answer(const std::string& json) {
        if (state_ != State::processing) return;
        const auto& data = json.size() > 240000 ? error("Response too large; use an export") : json;
        DWORD n = 0;
        if (!WriteFile(h_, data.data(), (DWORD)data.size(), &n, nullptr) || n != data.size()) {
            reset();
            return;
        }
        // DisconnectNamedPipe discards unread bytes. Wait for the client to
        // acknowledge or close, without flushing synchronously on the GUI.
        state_ = State::sent;
        since_ = GetTickCount64();
    }
    template<class Dispatch> void poll(Dispatch dispatch) {
        if (!enabled()) return;
        if (state_ == State::waiting) {
            if (!ConnectNamedPipe(h_, nullptr)) {
                DWORD err = GetLastError();
                if (err == ERROR_NO_DATA) reset();
                if (err != ERROR_PIPE_CONNECTED) return;
            }
            since_ = GetTickCount64();
            state_ = State::reading;
        }
        if (GetTickCount64() - since_ > 5000) { reset(); return; }
        if (state_ == State::processing) return;
        DWORD available = 0;
        if (!PeekNamedPipe(h_, nullptr, 0, nullptr, &available, nullptr) || available > 65536) {
            reset();
            return;
        }
        if (!available) return;
        if (state_ == State::sent) { reset(); return; }
        std::string raw(available, '\0');
        DWORD n = 0;
        if (!ReadFile(h_, raw.data(), available, &n, nullptr) || n != available) {
            reset();
            return;
        }
        state_ = State::processing;
        try {
            std::string action;
            auto args = decode(raw, action);
            std::string result = dispatch(action, args);
            if (!result.empty()) answer(result);  // empty means reply after rendering
        } catch (const std::exception& e) { answer(error(e.what())); }
    }
};
}
#endif
