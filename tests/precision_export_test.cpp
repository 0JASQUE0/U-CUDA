// The Windows save dialog returns CP_ACP. The worker always returns UTF-8.
#include "ucuda/storage/data_export.h"
#include "ucuda/domain/analysis_types.h"
#include <windows.h>
#include <filesystem>
#include <iostream>

namespace fs = std::filesystem;

int main() {
    try {
        std::cout << "Desktop export, ACP " << GetACP() << '\n';
        const auto root = fs::temp_directory_path() / ("ucuda-export-" + std::to_string(GetCurrentProcessId())
                                                      + "-" + std::to_string(GetTickCount64()));
        if (!fs::create_directory(root)) return 1;
        const auto source = root / L"исходные" / "result.csv";
        const bool cyrillic = GetACP() == 1251 || GetACP() == CP_UTF8;
        const auto dest = root / (cyrillic ? L"расчёты" : L"export") / (cyrillic ? L"фаза.csv" : L"phase.csv");
        fs::create_directory(source.parent_path());
        fs::create_directory(dest.parent_path());
        std::ofstream(source) << "t,x\n0,1.000000000000000000001\n";
        std::ofstream(source.parent_path() / "job.txt") << "x0=1.000000000000000000001\nrhs_x=max(x,y)\n";
        std::ofstream(source.parent_path() / "meta.json") << "{}\n";
        std::ofstream(source.parent_path() / "steps.csv") << "step\n1\n";
        if (!data_export::export_precision(source.u8string(), dest.string()) ||
            !fs::is_regular_file(dest) || fs::file_size(source) != fs::file_size(dest))
            throw std::runtime_error("Worker CSV export failed");
        auto base = dest;
        base.replace_extension();
        base += "_config.csv";
        std::ifstream config(base);
        std::string line;
        if (!std::getline(config, line) || line != "key,value" ||
            !std::getline(config, line) || line != "x0,\"1.000000000000000000001\"" ||
            !std::getline(config, line) || line != "rhs_x,\"max(x,y)\"")
            throw std::runtime_error("Rounded or malformed configuration");
        config.close();
        PrecisionOutput out;
        out.csv = source.u8string();
        const auto automatic = root / L"автосохранение";
        fs::create_directory(automatic);
        data_export::autosave_precision(out, automatic.u8string());
        if (!out.save_error.empty() || !fs::exists(automatic / L"исходные.csv") ||
            !fs::exists(automatic / L"исходные_steps.csv"))
            throw std::runtime_error("UTF-8 autosave directory failed");
        fs::create_directory(root / "busy_steps.csv");
        data_export::autosave_precision(out, (root / "busy.csv").u8string());
        if (out.save_error.find("busy_steps.csv") == std::string::npos || !fs::is_regular_file(source))
            throw std::runtime_error("Missing side file error or lost original");
        const auto job = source.parent_path() / "job.txt";
        const auto bytes = fs::file_size(job);
        data_export::autosave_precision(out, job.u8string());
        if (out.save_error.empty() || fs::file_size(job) != bytes)
            throw std::runtime_error("Export overwrote the original worker inputs");
        fs::remove(source.parent_path() / "meta.json");
        std::ofstream(dest) << "old";
        if (data_export::export_precision(source.u8string(), dest.string()) || fs::file_size(dest) != 3)
            throw std::runtime_error("Missing metadata replaced an earlier export");
        fs::remove_all(root);
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
