#pragma once
#ifdef _WIN32
#include "live_pipe.h"
#include "ucuda/application/app_model.h"
#include "ucuda/application/precision_jobs.h"
#include <cctype>
#include <array>

// Background TL jobs use the same local pipe as native analyses, without owning any windows.
namespace ucuda_live::precision_jobs {
using namespace ucuda::precision;

inline Params current_system(const AppModel& model, Params p) {
    require(!model.is_dae,"Import supports ODEs and maps, not DAEs");
    const auto& sys=model.bifurcation_session.sys;
    require(!sys.vars.empty() && sys.vars.size()<=3 && sys.vars.size()==sys.rhs.size(),
            "Use a system with 1 to 3 state variables");
    std::map<std::string,std::string> symbols;
    p["model"]="custom"; p["scheme"]=model.is_map?"map":"rk4";
    p["h"]=model.is_map?"1":model.step_h;
    for (auto k:rhs_keys) p.erase(k);
    auto field=[](const Params& values,const std::string& name){
        auto it=values.find(name);
        require(it!=values.end() && decimal(it->second),"Set a decimal value for "+name+" before import");
        return it->second;
    };
    for (size_t i=0;i<sys.vars.size();++i) {
        const auto& name=sys.vars[i];
        symbols[name]=std::string(1,"xyz"[i]);
        p[symbols[name]+"0"]=field(model.init_conditions,name);
    }
    for (size_t i=0;i<sys.params.size();++i) {
        const auto& name=sys.params[i];
        auto text=field(model.param_values,name);
        if (!i) { symbols[name]="p"; p["p"]=text; }
        else symbols[name]="("+text+")";
    }
    for (size_t i=0;i<sys.rhs.size();++i) {
        const auto& s=sys.rhs[i];
        std::string expr;
        for (size_t pos=0;pos<s.size();) {
            if (std::isdigit((unsigned char)s[pos]) || s[pos]=='.') {
                auto from=pos++;
                while (pos<s.size() && (std::isdigit((unsigned char)s[pos]) || s[pos]=='.')) ++pos;
                if (pos<s.size() && (s[pos]=='e' || s[pos]=='E')) {
                    ++pos;
                    if (pos<s.size() && (s[pos]=='+' || s[pos]=='-')) ++pos;
                    while (pos<s.size() && std::isdigit((unsigned char)s[pos])) ++pos;
                }
                expr+=s.substr(from,pos-from);
            } else if (std::isalpha((unsigned char)s[pos]) || s[pos]=='_') {
                auto from=pos++;
                while (pos<s.size() && (std::isalnum((unsigned char)s[pos]) || s[pos]=='_')) ++pos;
                auto id=s.substr(from,pos-from);
                require(id=="t" || symbols.count(id),"Unsupported function or symbol: "+id);
                expr+=symbols.count(id)?symbols.at(id):id;
            } else expr+=s[pos++];
        }
        p[rhs_keys[i]]=expr;
    }
    return validated(p);
}

inline std::string status(const Lab& lab,const Job& job) {
    const bool selected=lab.selected()==&job;
    const bool ready=selected && lab.samples();
    const std::string error=selected?lab.load_error():"";
    return "{\"id\":"+quote(job.id)+",\"state\":"+quote(job.state)+
        ",\"selected\":"+(selected?"true":"false")+",\"view_ready\":"+(ready?"true":"false")+
        ",\"load_error\":"+quote(error)+
        (selected?",\"headless\":true,\"view_note\":\"No window opens. view_ready indicates CSV data is loaded. Screenshots capture the desktop application only.\"":"")+
        (ready?",\"csv\":"+quote((job.dir/"result.csv").u8string()):"")+
        ",\"method\":"+quote(job.method())+",\"mode\":"+quote(job.compared()?"compare":job.mode())+
        ",\"progress\":"+std::to_string(job.progress.load())+",\"rows\":"+std::to_string(job.rows)+
        ",\"message\":"+quote(job.message)+",\"directory\":"+quote(job.dir.u8string())+
        (job.compared()?",\"left\":"+quote(job.left_id)+",\"right\":"+quote(job.right_id)+
            ",\"changed\":"+std::to_string(job.changed)+",\"ambiguous\":"+std::to_string(job.ambiguous):"")+"}";
}

inline std::string command(Lab& lab,const AppModel& model,const std::string& action,const Params& params) {
    if (action=="tl_status" && params.empty()) {
        std::string result="{\"jobs\":[";
        for (auto& job:lab.history()) {
            if (result.back()!='[') result+=',';
            result+=status(lab,*job);
        }
        return result+"]}";
    }
    if (action=="tl_run" || action=="tl_compare") {
        std::vector<std::string> ids;
        if (action=="tl_run") {
            Params p=params;
            if (p.count("model") && p.at("model")=="current") {
                p=current_system(model,preset(p.count("method")?p.at("method"):"trajectory"));
                for (auto& [k,v]:params) if (k!="model") p[k]=v;
                if (p.count("modes") && !params.count("mode")) p.erase("mode");
            }
            ids=lab.enqueue(p);
        } else {
            require(params.size()==2 && params.count("left") && params.count("right"),"Specify left and right job IDs");
            ids={lab.compare(lab.find(params.at("left")),lab.find(params.at("right")))};
        }
        std::string result="{\"ids\":[";
        for (auto& id:ids) {
            if (result.back()!='[') result+=',';
            result+=quote(id);
        }
        return result+"]}";
    }
    require(params.count("id")!=0,"Specify a TL job ID");
    auto& job=lab.find(params.at("id"));
    if (action=="tl_view") {
        auto type=params.count("view")?params.at("view"):"auto";
        require(known(type,views),"Unknown TL plot style");
        require(type!="map" || grid(job.method()),"Heatmap requires a grid");
        std::array<double,4> range{};
        int n=0;
        for (auto k:{"xmin","xmax","ymin","ymax"}) {
            if (params.count(k)) range[n++]=display_value(params.at(k));
        }
        require((!n || (n==4 && range[0]<range[1] && range[2]<range[3])) &&
                params.size()==1+params.count("view")+size_t(n),"Specify xmin < xmax and ymin < ymax together");
        lab.select(job);
        return status(lab,job);
    }
    require(params.size()==1,"Expected id only");
    if (action=="tl_cancel") lab.cancel(job);
    else if (action=="tl_export") {
        require(job.state=="done","Wait for completion");
        return "{\"csv\":"+quote((job.dir/"result.csv").u8string())+",\"job\":"+
            quote((job.dir/"job.txt").u8string())+",\"meta\":"+quote((job.dir/"meta.json").u8string())+"}";
    } else require(action=="tl_status","Unknown TL command");
    return status(lab,job);
}
} // namespace ucuda_live::precision_jobs
#endif
