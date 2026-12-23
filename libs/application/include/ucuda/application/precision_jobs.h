#pragma once
#ifdef _WIN32
#include "ucuda/platform/precision_worker.h"
#include <algorithm>
#include <array>
#include <charconv>
#include <chrono>
#include <cmath>
#include <deque>
#include <future>
#include <map>
#include <memory>
#include <sstream>
#include <string_view>
#include <vector>

namespace ucuda::precision {
inline auto active_jobs() { return platform::precision::snapshot(); }
namespace fs = std::filesystem;
using Params = std::map<std::string, std::string>;
inline constexpr const char* modes[] = {"float","double","quad_mixed","quad_full","octuple_mixed","octuple_full"};
inline constexpr const char* methods[] = {
    "trajectory","phase","bifurcation_1d","bifurcation_2d","basins","lle_1d","lle_2d",
    "ls_1d","ls_2d","lyapclass_1d","lyapclass_2d","dft","metrics","order","performance",
    "stability","fastsync","network","neural","rqa"
};
inline constexpr const char* models[] = {"decay","duffing","logistic","lorenz","custom"};
inline constexpr const char* schemes[] = {"rk4","midpoint","euler","map","symplectic"};
inline constexpr const char* views[] = {"auto","line","scatter","map","classes","aux","third"};
inline constexpr const char* rhs_keys[] = {"rhs_x","rhs_y","rhs_z"};

inline bool grid(const std::string& method) {
    return method == "basins" || method == "stability" || method == "rqa" ||
           method.find("_2d") != std::string::npos;
}
inline Params preset(const std::string& method) {
    Params p{{"method",method},{"mode","quad_full"},{"model","decay"},{"scheme","rk4"},
             {"n","16"},{"steps","128"},{"transient","0"},{"interval","8"},{"h","0.01"},
             {"x0","1"},{"y0","1"},{"z0","1"},{"p","0.4"},{"lo","0.5"},{"hi","1.5"},
             {"lo2","0.5"},{"hi2","1.5"},{"eps","1e-5"},{"coupling","0.1"}};
    if (method == "basins") {
        p["model"]="duffing"; p["lo"]="-1.75"; p["hi"]="1.75"; p["lo2"]="-1.25"; p["hi2"]="1.25";
        p["steps"]="1024"; p["h"]="0.05"; p["n"]="32";
    } else if (method == "bifurcation_1d") {
        p["model"]="logistic"; p["scheme"]="map"; p["x0"]="0.325"; p["p"]="3.9"; p["h"]="1";
        p["lo"]="2.75"; p["hi"]="4"; p["n"]="256"; p["transient"]="128"; p["steps"]="32";
    } else if (method == "phase") {
        p["model"]="lorenz"; p["p"]="28"; p["steps"]="3000";
    } else if (method == "stability") {
        p["steps"]="1"; p["h"]="1"; p["lo"]="-4"; p["hi"]="1"; p["lo2"]="-4"; p["hi2"]="4"; p["n"]="64";
    } else if (method == "rqa") {
        p["eps"]="0.05";
    } else if (method == "fastsync") {
        p["y0"]="0";
    }
    return p;
}

inline void require(bool test, const std::string& message) {
    if (!test) throw std::invalid_argument(message);
}
template<size_t N> inline bool known(const std::string& s, const char* const (&options)[N]) {
    return std::find(std::begin(options), std::end(options), s) != std::end(options);
}
inline int integer(std::string_view s) {
    int value = 0;
    auto parsed = std::from_chars(s.data(), s.data() + s.size(), value);
    require(parsed.ec == std::errc{} && parsed.ptr == s.data()+s.size(), "Invalid integer");
    return value;
}
// Validate the syntax only. Conversion to double here would change a Full job.
inline bool decimal(std::string_view s) {
    if (s.empty() || s.size()>128) return false;
    size_t i = (s[0]=='+' || s[0]=='-') ? 1 : 0;
    auto digits = [&] {
        size_t start = i;
        while (i<s.size() && s[i]>='0' && s[i]<='9') ++i;
        return i-start;
    };
    size_t count = digits();
    if (i<s.size() && s[i]=='.') { ++i; count += digits(); }
    if (!count) return false;
    if (i<s.size() && (s[i]=='e'||s[i]=='E')) {
        ++i;
        if (i<s.size() && (s[i]=='+'||s[i]=='-')) ++i;
        if (!digits()) return false;
    }
    return i==s.size();
}
inline Params validated(const Params& input) {
    const std::string method = input.count("method") ? input.at("method") : "trajectory";
    require(known(method,methods), "Unknown method");
    Params p = preset(method);
    for (const auto& [key,value] : input) {
        require(p.count(key) || known(key,rhs_keys), "Unknown job field: " + key);
        p[key] = value;
    }
    const auto& model = p.at("model");
    require(known(model,models) && known(p.at("mode"),modes), "Unknown model or precision");
    if (model=="logistic") {
        require(!input.count("scheme") || input.at("scheme")=="map", "Logistic map requires scheme=map");
        require(!input.count("h") || input.at("h")=="1", "Logistic map requires h=1");
        p["scheme"]="map"; p["h"]="1";
    } else if (!input.count("scheme") && p["scheme"]=="map") {
        p["scheme"]="rk4"; if (!input.count("h")) p["h"]="0.01";
    }
    const auto& scheme = p.at("scheme");
    require(known(scheme,schemes), "Unknown scheme");
    require(method!="basins" || model=="duffing", "Basins require model=duffing");
    require(scheme!="symplectic" || model=="duffing","Symplectic scheme requires model=duffing");
    require(scheme!="map" || model=="logistic" || model=="custom","Map requires a discrete model");
    if (method=="stability" || method=="order" || method=="performance" || method=="network" || method=="neural" || method=="fastsync")
        require(model=="decay" && scheme!="map","Use decay with RK4, midpoint or Euler");
    if (scheme=="map" || method=="stability") p["h"]="1";
    if (method=="stability") { p["steps"]="1"; p["transient"]="0"; }
    if (model=="custom") {
        require(p.count("rhs_x") && !p.at("rhs_x").empty(), "Missing rhs_x");
        for (auto k : rhs_keys) {
            if (!p.count(k)) continue;
            const auto& s = p.at(k);
            require(s.size()<=384 && s.find_first_not_of("0123456789.+-*/^()exyzptE ")==std::string::npos,
                    "Use x,y,z,t,p and arithmetic expressions for custom models");
            if (s.empty()) p.erase(k);
        }
        require(!p.count("rhs_z") || p.count("rhs_y"), "Missing rhs_y");
    } else {
        for (auto key : rhs_keys) require(!p.count(key), "RHS requires model=custom");
    }
    for (auto key : {"x0","y0","z0","h","p","lo","hi","lo2","hi2","eps","coupling"}) {
        const auto& s=p.at(key);
        require(decimal(s),std::string("Invalid number: ")+key);
        if (key==std::string_view("eps") || key==std::string_view("h"))
            require(s[0]!='-' && s.substr(0,s.find_first_of("eE")).find_first_of("123456789")!=std::string::npos,
                    std::string(key)+" must be positive");
    }
    int n = integer(p.at("n")), steps=integer(p.at("steps")), transient=integer(p.at("transient")), interval=integer(p.at("interval"));
    require(n>=2 && n <= (grid(method) ? 1024 : 1048576),"Invalid grid size");
    require(steps>=1 && steps<=65536 && transient>=0 && transient<=65536 && interval>=1 && interval<=65536,
            "Check steps, transient and interval");
    if (method=="dft" || method=="rqa") require(steps>=2 && steps<=512,"DFT and RQA require 2..512 steps");
    if (method=="order" || method=="performance") require(!transient && steps<=16384, "Order and performance require transient=0 and up to 16384 steps");
    if (method=="bifurcation_1d") require(int64_t(n)*steps<=1048576,"n * steps exceeds 1048576");
    return p;
}

inline std::string first_text(const fs::path& path) {
    std::ifstream in(path, std::ios::binary);
    char text[2048];
    in.read(text,sizeof(text));
    return std::string(text, static_cast<size_t>(in.gcount()));
}
inline double display_value(std::string_view s, bool* out_of_range=nullptr) {
    double d=0;
    if (!s.empty() && s.front()=='+') s.remove_prefix(1);
    auto r=std::from_chars(s.data(),s.data()+s.size(),d);
    if (out_of_range && r.ec==std::errc::result_out_of_range && r.ptr==s.data()+s.size() && decimal(s)) {
        *out_of_range=true;
        return 0; // The affected column cannot be plotted. Keep the original file available for comparison.
    }
    require(r.ec==std::errc{} && r.ptr==s.data()+s.size() && std::isfinite(d), "Not representable on double plot axes");
    return d;
}

struct Samples {
    std::vector<double> x, y, value, aux, classes, third;
    bool x_unavailable=false, y_unavailable=false, value_unavailable=false, aux_unavailable=false, third_unavailable=false;
    int nx=0, ny=0;
    size_t changed=0, ambiguous=0;
    std::string first_row;
};

// Read a separate display copy. Comparisons always use the unmodified files.
inline std::shared_ptr<Samples> read_samples(const fs::path& path, bool is_grid) {
    auto s=std::make_shared<Samples>();
    std::ifstream in(path);
    std::string line;
    require(std::getline(in,line) && (line=="i,j,x,y,value,aux,class,third"),
            "Unexpected precision CSV header");
    while (std::getline(in,line)) {
        const size_t k=s->x.size();
        require(k<1048576 && line.size()<8192,"Precision CSV exceeds display limit");
        if (!k) s->first_row=line;
        std::string_view fields[8];
        size_t offset=0;
        for (auto& f:fields) {
            require(offset<line.size(),"Missing CSV field");
            const size_t comma=line.find(',',offset);
            f=std::string_view(line).substr(offset,comma-offset);
            offset=comma==std::string::npos?line.size():comma+1;
        }
        require(offset==line.size() && line.back()!=',',"Unexpected extra CSV columns");
        int i=integer(fields[0]), j=integer(fields[1]);
        if (is_grid) {
            require(i>=0 && i<1024 && j>=0 && j<1024,"Invalid grid indices");
            if (j==0) s->nx=i+1;
            require(s->nx && k%size_t(s->nx)==size_t(i) && k/size_t(s->nx)==size_t(j),"Inconsistent grid order");
            s->ny=j+1;
        }
        s->x.push_back(display_value(fields[2],&s->x_unavailable));
        s->y.push_back(display_value(fields[3],&s->y_unavailable));
        s->value.push_back(display_value(fields[4],&s->value_unavailable));
        s->aux.push_back(display_value(fields[5],&s->aux_unavailable));
        s->third.push_back(display_value(fields[7],&s->third_unavailable));
        int c=integer(fields[6]);
        s->classes.push_back(c);
        if (c==1) ++s->changed;
        if (c==-1) ++s->ambiguous;
    }
    require(in.eof() && !s->x.empty(),"Empty or truncated CSV");
    if (is_grid) require(s->nx>=2 && s->ny>=2 && s->x.size()==size_t(s->nx*s->ny),"Incomplete grid");
    return s;
}

struct Job {
    std::string id, state="queued", message, meta, left_id, right_id;
    fs::path dir;
    Params params;
    std::atomic<int> progress{0};
    std::atomic<bool> cancel{false};
    size_t rows=0, changed=0, ambiguous=0;
    bool compared() const { return !left_id.empty(); }
    const std::string& method() const { return params.at("method"); }
    const std::string& mode() const { return params.at("mode"); }
    std::string label() const {
        auto number=[](const std::string& id) { return "#"+id.substr(id.rfind('-')+1); };
        return number(id)+"    "+method()+"    "+(compared()?number(left_id)+" - "+number(right_id):mode());
    }
};

inline std::shared_ptr<Samples> execute(Job& job, const Params& fields) {
    std::ofstream out(job.dir / "job.txt",std::ios::binary);
    for (const auto& [key,val] : fields) out<<key<<'='<<val<<'\n';
    out.close();
    require(out.good(),"Cannot write job.txt");
    auto code=platform::precision::run(job.dir, job.cancel, job.progress);
    if (job.cancel.load()) return {};
    if (code) {
        auto error=first_text(job.dir/"error.txt");
        throw std::runtime_error(error.empty()?"Worker exit "+std::to_string(code):error);
    }
    require(fs::is_regular_file(job.dir/"meta.json") && fs::file_size(job.dir/"meta.json")>0,
            "Missing metadata from precision worker");
    return read_samples(job.dir/"result.csv",grid(job.method()));
}

class Lab {
    std::vector<std::unique_ptr<Job>> history_;
    std::future<std::shared_ptr<Samples>> run_, reload_;
    std::string reload_id_;
    Job* active_=nullptr;
    Job* selected_=nullptr;
    std::shared_ptr<Samples> data_;
    std::string load_error_;
    int revision_=0;

    Job& submit(Params params) {
        fs::path root=platform::precision::output_dir();
        fs::create_directories(root);
        auto job=std::make_unique<Job>();
        const auto stamp=std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::system_clock::now().time_since_epoch()).count();
        job->id=std::to_string(stamp)+"-"+std::to_string(GetCurrentProcessId())+"-"+std::to_string(history_.size()+1);
        job->dir=root/fs::path(job->id);
        require(fs::create_directory(job->dir),"Job directory exists");
        job->params=std::move(params);
        history_.push_back(std::move(job));
        return *history_.back();
    }
public:
    const auto& history() const { return history_; }
    const Job* selected() const { return selected_; }
    const Samples* samples() const { return data_.get(); }
    const std::string& load_error() const { return load_error_; }
    int revision() const { return revision_; }
    Job& find(const std::string& id) const {
        for (const auto& job:history_) if (job->id==id) return *job;
        throw std::invalid_argument("Unknown TL job id");
    }
    void select(Job& job) {
        if (selected_==&job && load_error_.empty()) return;
        selected_=&job; data_.reset(); load_error_.clear(); ++revision_;
    }
    std::vector<std::string> enqueue(Params request) {
        require(history_.size()<512,"Job history full. Start a new instance.");
        const bool multiple=request.count("modes");
        require(!(multiple && request.count("mode")),"Specify mode or modes");
        const auto list=multiple?request.at("modes"):(request.count("mode")?request.at("mode"):"quad_full");
        request.erase("modes");
        require(!list.empty() && list.back()!=',',"Empty mode");
        std::istringstream input(list);
        std::vector<Params> batch;
        for (std::string mode;std::getline(input,mode,',');) {
            require(known(mode,modes) && (multiple || mode==list),"Unknown precision");
            require(std::none_of(batch.begin(),batch.end(),[&](const auto& p){return p.at("mode")==mode;}),"Duplicate mode");
            request["mode"]=mode;
            batch.push_back(validated(request));
        }
        require(history_.size()+batch.size()<=512,"Job history full");
        std::vector<std::string> ids;
        for (auto& p:batch) {
            auto& job=submit(std::move(p)); select(job); ids.push_back(job.id);
        }
        return ids;
    }
    std::string compare(Job& a,Job& b) {
        require(history_.size()<512,"Job history full");
        require(a.state=="done" && b.state=="done" && !a.compared() && !b.compared(),"Select two completed runs");
        auto params=a.params;
        params["mode"]=b.mode();
        require(params==b.params,"Comparison requires identical inputs apart from mode");
        auto& job=submit(a.params);
        job.left_id=a.id; job.right_id=b.id;
        select(job);
        return job.id;
    }
    void cancel(Job& job) {
        if (job.state=="queued") job.state="cancelled";
        else if (job.state=="running") job.cancel.store(true);
        else throw std::invalid_argument("Cannot cancel a finished job");
    }
    void tick(bool busy) {
        using namespace std::chrono_literals;
        if (active_ && run_.wait_for(0ms)==std::future_status::ready) {
            Job& job=*active_; active_=nullptr;
            try {
                auto data=run_.get();
                if (job.cancel.load()) job.state="cancelled";
                else {
                    job.state="done"; job.progress.store(100);
                    job.rows=data->x.size(); job.changed=data->changed; job.ambiguous=data->ambiguous;
                    job.meta=first_text(job.dir/"meta.json");
                    if (selected_==&job) { data_=std::move(data); ++revision_; }
                }
            } catch (const std::exception& e) { job.message=e.what(); job.state="failed"; }
        }
        if (reload_.valid() && reload_.wait_for(0ms)==std::future_status::ready) {
            try {
                auto data=reload_.get();
                if (selected_ && reload_id_==selected_->id) { data_=std::move(data); ++revision_; }
            } catch (const std::exception& e) {
                if (selected_ && reload_id_==selected_->id) load_error_=e.what();
            }
        }
        if (!reload_.valid() && selected_ && !data_ && selected_->state=="done" && load_error_.empty()) {
            reload_id_=selected_->id;
            reload_=std::async(std::launch::async,read_samples,selected_->dir/"result.csv",grid(selected_->method()));
        }
        if (active_ || busy) return;
        for (const auto& ptr:history_) {
            auto& job=*ptr;
            if (job.state!="queued") continue;
            Params fields=job.params;
            if (job.compared()) fields={{"method","compare"},{"left",find(job.left_id).dir.u8string()},
                                         {"right",find(job.right_id).dir.u8string()}};
            try {
                run_=std::async(std::launch::async,execute,std::ref(job),std::move(fields));
                job.state="running"; active_=&job;
            } catch (const std::exception& e) { job.state="failed"; job.message=e.what(); }
            break;
        }
    }
    void stop() {
        for (const auto& job:history_) if (job->state=="queued"||job->state=="running") cancel(*job);
        if (run_.valid()) run_.wait();
        if (reload_.valid()) reload_.wait();
    }
    ~Lab() { stop(); }
};
} // namespace ucuda::precision
#endif
