#pragma once
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <atomic>
#include <filesystem>
#include <fstream>
#include <memory>
#include <mutex>
#include <vector>
#include <stdexcept>
#include <string>

namespace platform::precision {
namespace fs = std::filesystem;

// Resolve executables relative to the actual desktop binary, never the job directory or PATH.
inline fs::path worker_path() {
    wchar_t file[32768];
    const DWORD n = GetModuleFileNameW(nullptr, file, 32768);
    if (!n || n >= 32768) throw std::runtime_error("Cannot locate U-CUDA.exe");
    return fs::path(file).parent_path() / L"ucuda-precision.exe";
}

inline fs::path output_dir() {
    for (const auto* key : {L"U_CUDA_MCP_OUTPUT", L"LOCALAPPDATA"}) {
        wchar_t value[32768];
        DWORD n = GetEnvironmentVariableW(key, value, 32768);
        if (!n) continue;
        if (n >= 32768 || !fs::path(value).is_absolute())
            throw std::runtime_error("Precision output directory must be absolute");
        return fs::path(value) / (key[0] == L'U' ? L"Precision" : L"U-CUDA\\Precision");
    }
    throw std::runtime_error("No local directory for precision results");
}

struct Handle {
    HANDLE value;
    explicit Handle(HANDLE h) : value(h) {}
    ~Handle() { if (value) CloseHandle(value); }
    Handle(const Handle&) = delete;
    Handle& operator=(const Handle&) = delete;
};

// Workers own their status. A UI snapshot may outlive the session, so it only
// keeps command flags alive, never pointers into the application or its tokens.
struct Commands {
    std::atomic<bool> pause{false}, stop{false};
};
struct Status {
    std::shared_ptr<Commands> commands = std::make_shared<Commands>();
    std::string label, stage = "queued";
    double percent = 0, eta = -1, seconds = 0;
    bool checkpoint = false, can_pause = true;
    std::shared_ptr<std::atomic<bool>> native_cancel;
    std::shared_ptr<std::atomic<float>> native_progress;
    ULONGLONG started = 0;
    double initial = 0, scale = 100;
};
inline std::mutex status_guard;
inline std::vector<std::weak_ptr<Status>> running;

inline void publish(const std::shared_ptr<Status>& job) {
    std::lock_guard<std::mutex> guard(status_guard);
    for (auto& weak:running) if (weak.expired()) { weak=job; return; }
    running.emplace_back(job);
}

inline std::vector<Status> snapshot() {
    std::lock_guard<std::mutex> guard(status_guard);
    std::vector<Status> result;
    for (auto it=running.begin(); it!=running.end();) {
        if (auto job=it->lock()) {
            result.push_back(*job);
            auto& view=result.back();
            if (view.native_progress) {
                if (view.started) view.seconds+=.001*(GetTickCount64()-view.started);
                double percent=view.scale*view.native_progress->load();
                if (percent>view.percent && percent<=view.scale) view.percent=percent;
                if (view.seconds>.35 && view.percent>view.initial)
                    view.eta=view.seconds*(100-view.percent)/(view.percent-view.initial);
                if (view.commands->pause.load() && view.stage!="paused") view.stage="pausing";
                if (view.native_cancel->load()) view.stage="stopping";
            }
            ++it;
        } else it=running.erase(it);
    }
    return result;
}

// In-process kernels can pause only at launch boundaries. Hold the engine's
// turn so the module cache and buffers cannot change under a suspended job.
class BatchControl {
    std::shared_ptr<Status> job;
public:
    template<class Request>
    BatchControl(const Request& req,const char* label,double fraction=0) {
        if (!req.cancel || !req.progress) return;
        job=std::make_shared<Status>();
        job->label=std::string(label)+" / CUDA";
        job->native_progress=req.progress;
        job->native_cancel=req.cancel;
        job->initial=fraction*100;
        job->started=GetTickCount64();
        job->stage="integrating";
        publish(job);
    }
    void boundary(double fraction,bool can_pause,double scale=100) {
        if (!job) return;
        auto& command=*job->commands;
        {
            std::lock_guard<std::mutex> guard(status_guard);
            job->percent=scale*fraction;
            job->scale=scale;
            job->can_pause=can_pause;
            if (!command.pause.load()) return;
            job->seconds+=.001*(GetTickCount64()-job->started);
            job->started=0;
            job->stage="paused";
        }
        while (command.pause.load() && !job->native_cancel->load()) Sleep(40);
        std::lock_guard<std::mutex> guard(status_guard);
        job->started=GetTickCount64();
        job->stage="integrating";
    }
    void clustering() {
        if (!job) return;
        std::lock_guard<std::mutex> guard(status_guard);
        job->stage="clustering";
        job->percent=90;
        job->scale=0;
    }
};

// Only the background thread enters this function. The mutex is shared with the MCP
// batch runner in other windows and is released on the same thread that acquired it.
template<class Progress>
inline DWORD run(const fs::path& dir, std::atomic<bool>& cancel, Progress& progress, bool compiled_krs=false,
                 bool gpu=true, const std::string& label="Precision Lab") {
    auto exe = worker_path();
    if (!fs::is_regular_file(exe)) throw std::runtime_error("Missing ucuda-precision.exe next to U-CUDA.exe");
    auto status=std::make_shared<Status>();
    status->label=label+(gpu ? " / CUDA" : " / CPU");
    publish(status);
    auto& command=*status->commands;
    auto stopped=[&] {
        if (command.stop.load()) cancel.store(true);
        return cancel.load();
    };
#ifdef UCUDA_PRECISION_TEST_LOCK
    // A mock worker must never take a live application's device lock.
    const std::wstring name=L"Local\\UCudaMockGPU-"+std::to_wstring(GetCurrentProcessId());
    Handle mutex(gpu ? CreateMutexW(nullptr,FALSE,name.c_str()) : nullptr);
#else
    Handle mutex(gpu ? CreateMutexW(nullptr, FALSE, L"Local\\UCudaResearchGPU") : nullptr);
#endif
    if (gpu && !mutex.value) throw std::runtime_error("Cannot open GPU lock");
    struct Lock {
        HANDLE handle;
        bool held=false;
        bool acquire() {
            if (!handle || held) return true;
            const DWORD r=WaitForSingleObject(handle,80);
            if (r==WAIT_TIMEOUT) return false;
            if (r!=WAIT_OBJECT_0 && r!=WAIT_ABANDONED) throw std::runtime_error("Cannot acquire GPU lock");
            return held=true;
        }
        void release() {
            if (held) ReleaseMutex(handle);
            held=false;
        }
        ~Lock() { release(); }
    } lock{mutex.value};
    while (!stopped()) {
        const bool pause=command.pause.load();
        if (!pause && lock.acquire()) break;
        if (pause) Sleep(80);
        std::lock_guard<std::mutex> guard(status_guard);
        status->stage=pause ? "paused" : "queued";
    }
    if (stopped()) return ERROR_CANCELLED;
    {
        std::lock_guard<std::mutex> guard(status_guard);
        status->stage="starting";
    }
    auto last=GetTickCount64();
    bool requested=false, paused=false, resuming=false;
    std::wstring cmd = L"\"" + exe.wstring() + L"\" \"" + dir.wstring() + L"\"";
    if (compiled_krs) cmd += L" --compiled-krs";
    STARTUPINFOW start{};
    start.cb = sizeof(start);
    PROCESS_INFORMATION process{};
    if (!CreateProcessW(exe.c_str(), cmd.data(), nullptr, nullptr, FALSE, CREATE_NO_WINDOW,
                        nullptr, exe.parent_path().c_str(), &start, &process))
        throw std::runtime_error("Cannot start ucuda-precision.exe, Windows error " + std::to_string(GetLastError()));
    Handle proc(process.hProcess), thread(process.hThread);
    ULONGLONG cancelled = 0;
    for (;;) {
        DWORD r = WaitForSingleObject(proc.value, 80);
        if (r == WAIT_OBJECT_0) break;
        if (r != WAIT_TIMEOUT) throw std::runtime_error("Worker wait failed");
        if (stopped() && !cancelled) {
            std::ofstream(dir / L"cancel").put('1');
            cancelled = GetTickCount64();
        }
        // Only our dedicated worker is eligible for forced termination after a failed cooperative stop.
        if (cancelled && GetTickCount64() - cancelled > 5000) {
            if (!TerminateProcess(proc.value, ERROR_CANCELLED) && WaitForSingleObject(proc.value, 0) != WAIT_OBJECT_0)
                throw std::runtime_error("Cannot stop worker");
            if (WaitForSingleObject(proc.value, 5000) != WAIT_OBJECT_0)
                throw std::runtime_error("Worker did not stop");
            return ERROR_CANCELLED;
        }
        const auto now=GetTickCount64();
        std::error_code ec;
        const bool ack=fs::exists(dir/L"paused",ec);
        if (resuming && !ack && !ec) resuming=false;
        if (!cancelled && !requested && !resuming && command.pause.load()) {
            std::ofstream out(dir/L"pause");
            out.put('1');
            out.close();
            requested=out.good();
        }
        // Never relinquish the GPU until the worker has reached a safe point.
        if (requested && ack && !paused) {
            lock.release();
            paused=true;
        }
        // Finish a full handshake even if Resume was clicked before the acknowledgement.
        // Otherwise an old acknowledgement could release the lock on the next pause.
        if (paused && !command.pause.load() && !cancelled && lock.acquire()) {
            fs::remove(dir/L"pause",ec);
            if (!ec) {
                resuming=paused;
                requested=paused=false;
                last=now;
            }
        }
        double percent,eta;
        std::string stage;
        const bool valid=bool(std::ifstream(dir/L"status.txt")>>percent>>eta>>stage)
                        && percent>=0 && percent<=100;
        const bool checkpoint=fs::is_regular_file(dir/L"checkpoint.txt",ec);
        if (valid) progress.store(static_cast<int>(percent));
        else {
            int legacy=0;
            if ((std::ifstream(dir/L"progress.txt")>>legacy) && legacy>=0 && legacy<=100)
                progress.store(legacy);
        }
        std::lock_guard<std::mutex> guard(status_guard);
        if (!paused) status->seconds+=.001*(now-last);
        last=now;
        if (valid) {
            status->percent=percent;
            status->eta=eta;
            status->stage=stage;
        }
        status->checkpoint=checkpoint;
        if (cancelled) status->stage="stopping";
        else if (paused) status->stage=command.pause.load() ? "paused" : "queued";
        else if (requested) status->stage="pausing";
        else if (resuming) status->stage="resuming";
    }
    DWORD code;
    if (!GetExitCodeProcess(proc.value, &code)) throw std::runtime_error("Worker exit code unavailable");
    return code;
}
} // namespace platform::precision
#endif
