#define UCUDA_PRECISION_TEST_LOCK
#include "ucuda/application/precision_jobs.h"

#include <iostream>
#include <process.h>
#include <thread>

using namespace ucuda::precision;

namespace {
template<class F> void reject(F attempt) {
    try { attempt(); } catch (const std::invalid_argument&) { return; }
    throw std::runtime_error("Invalid input accepted");
}

// Test executable's private copy impersonates the packaged worker in a fresh directory.
int worker(const fs::path& dir) {
    auto task=first_text(dir/"job.txt");
    require(!task.empty(),"Missing job");
    if (task.find("mode=octuple_full\n")!=std::string::npos) {
        std::ofstream(dir/"progress.txt") << "51\n";
        auto paused=[&] {
            std::error_code ec;
            const bool exists=fs::exists(dir/"pause",ec);
            // Windows can return access denied while the parent deletes the marker.
            if (ec && ec!=std::errc::permission_denied) throw std::system_error(ec);
            return exists || bool(ec);
        };
        for (int i=0;i<500 && !fs::exists(dir/"cancel");++i) {
            if (paused()) {
                std::ofstream(dir/"paused").put('1');
                while (paused() && !fs::exists(dir/"cancel")) Sleep(10);
                fs::remove(dir/"paused");
                std::ofstream(dir/"resumed").put('1');
            }
            Sleep(10);
        }
        if (fs::exists(dir/"cancel")) std::ofstream(dir/"stopped") << "1";
        return 2;
    }
    if (task.find("mode=float\n")!=std::string::npos) {
        std::ofstream(dir/"error.txt") << "mock failure";
        return 3;
    }
    bool diff=task.find("method=compare\n")!=std::string::npos;
    if (diff) require(task.find("left=")!=std::string::npos && task.find("right=")!=std::string::npos,
                      "Missing source directories");
    std::ofstream(dir/"meta.json") << "{\"complete\":true,\"rows\":2}";
    std::ofstream(dir/"result.csv")<<"i,j,x,y,value,aux,class,third\n"
        <<"0,0,1,1,"<<(diff?"1e-36":"1.000000000000000000000000000000000001")<<",0,1,0\n"
        <<"1,0,2,2,2,0,-1,0\n";
    return 0;
}

void validate() {
    for (auto method:methods) for (auto mode:modes) {
        auto p=preset(method); p["mode"]=mode;
        require(validated(p)==p,"Preset mismatch");
    }
    for (auto value:{"NaN","Inf","1,5","1e","1\nh=2","1.2.3","", "1e-2 "})
        reject([&]{validated({{"x0",value}});});
    reject([]{validated({{"model","custom"},{"rhs_x","p=x"}});});
    reject([]{validated({{"method","basins"},{"n","1025"}});});
    reject([]{validated({{"method","rqa"},{"steps","513"}});});
    reject([]{validated({{"method","bifurcation_1d"},{"n","1048576"},{"steps","2"}});});
    reject([]{validated({{"method","order"},{"transient","1"}});});
    reject([]{validated({{"left","ignored"}});});
    reject([]{validated({{"h","0.0e+4"}});});
}

void inspect_csv(const fs::path& file) {
    const std::string head="i,j,x,y,value,aux,class,third\n";
    const std::string good=head+"0,0,1,1,1e-900,0,0,0\n1,0,2,1,2,0,1,0\n0,1,1,2,2,0,1,0\n1,1,2,2,2,0,-1,0\n";
    std::ofstream(file)<<good;
    auto s=read_samples(file,true);
    require(s->nx==2 && s->ny==2 && s->value_unavailable && s->changed==2 && s->ambiguous==1,
            "Extended range must not discard the class map");
    std::ofstream(file)<<good.substr(0,good.rfind("1,1,"));
    reject([&]{read_samples(file,true);});
    std::ofstream(file)<<head<<"0,0,1,nan,1,1,0,1\n";
    reject([&]{read_samples(file,false);});
    std::ofstream(file)<<head<<"0,0,1,1,1,1,0,1,\n";
    reject([&]{read_samples(file,false);});
}

void run_tests(const fs::path& dir) {
    require(SetEnvironmentVariableW(L"U_CUDA_MCP_OUTPUT",dir.c_str()),"Cannot isolate profile");
    validate();
    inspect_csv(dir/"display.csv");
    Lab lab;
    auto until=[&](auto condition) {
        for (int i=0;i<2000;++i) {
            lab.tick(false);
            if (condition()) return;
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }
        throw std::runtime_error("Queue did not reach expected state");
    };
    reject([&]{lab.enqueue({{"modes","float,float"}});});
    reject([&]{lab.enqueue({{"modes","quad_full,unknown"}});});
    require(lab.history().empty(),"Rejected batch must be atomic");
    const std::string exact="1.000000000000000000000000000000000001";
    auto ids=lab.enqueue({{"modes","float,double,quad_full"},{"x0",exact},{"steps","2"}});
    auto& a=lab.find(ids.at(1)); auto& b=lab.find(ids.at(2));
    lab.tick(true);
    require(lab.find(ids[0]).state=="queued","Running while GPU busy");
    until([&]{return b.state=="done";});
    require(lab.find(ids[0]).state=="failed" && lab.find(ids[0]).message=="mock failure",
            "Worker diagnostic lost");
    require(a.state=="done" && b.rows==2 && lab.samples() && a.dir!=b.dir,"Missing or overwritten output");
    require(first_text(b.dir/"job.txt").find("x0="+exact+"\n")!=std::string::npos,"Decimal input rounded");
    auto& diff=lab.find(lab.compare(a,b));
    until([&]{return diff.state=="done";});
    require(lab.samples()->value.front()==1e-36 && diff.changed==1 && diff.ambiguous==1,
            "Difference must use worker output");
    lab.select(a);
    until([&]{return lab.samples()!=nullptr;});
    require(lab.samples()->first_row.find(exact)!=std::string::npos,"History reloaded wrong file");
    auto more=lab.enqueue({{"modes","double,octuple_full,quad_full"},{"steps","2"}});
    auto& other=lab.find(more[0]); auto& active=lab.find(more[1]); auto& queued=lab.find(more[2]);
    lab.cancel(queued);
    until([&]{return active.progress.load()==51;});
    auto live=active_jobs();
    require(live.size()==1,"Running precision task missing");
    auto commands=live.front().commands;
    commands->pause.store(true);
    until([&]{auto jobs=active_jobs(); return !jobs.empty() && jobs.front().stage=="paused";});
    const std::wstring name=L"Local\\UCudaMockGPU-"+std::to_wstring(GetCurrentProcessId());
    platform::precision::Handle gpu(OpenMutexW(SYNCHRONIZE|MUTEX_MODIFY_STATE,FALSE,name.c_str()));
    require(gpu.value!=nullptr,"GPU lock absent while paused");
    const auto acquired=WaitForSingleObject(gpu.value,500);
    require(acquired==WAIT_OBJECT_0,"Paused job held the GPU, wait result "+std::to_string(acquired));
    commands->pause.store(false);
    Sleep(180);
    require(!fs::exists(active.dir/"resumed"),"Resumed before owning the GPU");
    ReleaseMutex(gpu.value);
    until([&]{
        require(active.state=="running","Unexpected worker exit on resume: "+active.message);
        return fs::exists(active.dir/"resumed");
    });
    reject([&]{lab.compare(a,other);});
    lab.cancel(active);
    until([&]{return active.state=="cancelled";});
    require(fs::exists(active.dir/"stopped") && queued.state=="cancelled" && !fs::exists(queued.dir/"job.txt"),
            "Cancel failed");
}
} // namespace

int wmain(int argc,wchar_t** argv) {
    try {
        if (argc==2) {
            if (std::wstring(argv[1])!=L"--test") {
                try { return worker(argv[1]); }
                catch (const std::exception& e) {
                    std::ofstream(fs::path(argv[1])/"error.txt")<<e.what();
                    return 1;
                }
            }
            run_tests(platform::precision::worker_path().parent_path());
            return 0;
        }
        auto dir=fs::temp_directory_path()/(L"U CUDA тест "+std::to_wstring(GetCurrentProcessId())+
                                           L"-"+std::to_wstring(GetTickCount64()));
        require(fs::create_directory(dir),"Cannot create private test directory");
        auto client=dir/L"test.exe";
        fs::copy_file(fs::absolute(argv[0]),client);
        fs::copy_file(client,dir/L"ucuda-precision.exe");
        auto result=_wspawnl(_P_WAIT,client.c_str(),L"test",L"--test",nullptr);
        require(result==0,"Queue test failed");
        fs::remove_all(dir);
        std::cout<<"Precision queue CPU tests passed\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr<<e.what()<<'\n';
        return 1;
    }
}
