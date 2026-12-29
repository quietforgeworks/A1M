// R1-7A workbench integration. Robotune 0.3.0, copyright Black AI Inc., MIT.
// One call per host cycle. No transport factories, hardware driver or worker thread.
#include <pybind11/pybind11.h>
#include <pybind11/eigen.h>
#include <pybind11/stl.h>
#include "robotune/controller.h"
#include "robotune/protocol.h"
#include "robotune/sim.h"
#include <cmath>
#include <stdexcept>
#include <dispatch/dispatch.h>
#include <atomic>
#include <algorithm>
#include <vector>
#include <limits>
namespace py = pybind11;
namespace robotune {
using V7 = Eigen::Matrix<double,7,1>;
using M37 = Eigen::Matrix<double,3,7>;
using M710 = Eigen::Matrix<double,7,10>;
using M75 = Eigen::Matrix<double,7,5>;
using M47 = Eigen::Matrix<double,4,7>;
using Mat = Eigen::MatrixXd;
static void require(bool value, const char* message) {
    if (!value) throw std::invalid_argument(message);
}
// System GCD workers handle independent immutable IK / FK jobs only.
// No worker touches the ArmController or writes to a transport.
template<typename Fn> void parallel_samples(int count,int grain,Fn fn){
    int groups=std::min(6,(count+grain-1)/grain);
    if(groups<2){for(int i=0;i<count;++i)fn(i);return;}
    struct Work {Fn* fn;int n,groups;std::exception_ptr exception[6];};
    Work work{&fn,count,groups,{}};
    dispatch_apply_f(groups,dispatch_get_global_queue(QOS_CLASS_USER_INITIATED,0),&work,
        [](void* ptr,size_t index){
            auto& w=*static_cast<Work*>(ptr);
            try {
                for(int i=(int)index;i<w.n;i+=w.groups)(*w.fn)(i);
            } catch(...){w.exception[index]=std::current_exception();}
        });
    for(int i=0;i<groups;++i)if(work.exception[i])std::rethrow_exception(work.exception[i]);
}
static Iso3 frame(const Eigen::Matrix4d& a) {
    require(a.allFinite() && (a.row(3)-Eigen::RowVector4d(0,0,0,1)).norm()<1.e-8,
        "invalid homogeneous transform");
    Iso3 t(a);
    require(std::abs(t.linear().determinant()-1)<1e-6 &&
        (t.linear().transpose()*t.linear()-Mat3::Identity()).norm()<1.e-6,"invalid rotation");
    return t;
}
class HostBuffer final : public ArmTransport {
public:
    JointCommands output{};
    JointFeedbacks input{};
    uint64_t cycles=0;
    std::string name() const override { return "workbench-memory-only"; }
    bool open(std::string*) override { return false; }
    bool is_open() const override { return false; }
    void close() override {}
    void stop_all() override {}
    void clear_faults() override {}
    void reset_motors() override {}
    void send(const JointCommands& cmds) override { output=cmds; ++cycles; }
    JointFeedbacks feedback() const override { return input; }
    TransportStats stats() const override { return {}; }
};
// A checked Cartesian path is paced by the owner's common clock. A reference
// consists of position, velocity AND acceleration for the same instant.
class Reference final : public Trajectory {
public:
    JointRef ref{7};
    double duration() const override { return 1.; }
    JointRef sample(double) const override { return ref; }
};
class WorkbenchBridge {
    Config cfg;
    RobotModel base;
    std::unique_ptr<ArmController> core;
    std::shared_ptr<Reference> ref = std::make_shared<Reference>();
    HostBuffer* host = nullptr;
    bool active=false;
    bool starting=false;
    bool stopped_start=false;
    double recovery_clock=0.;
    V7 origin=V7::Zero();
    IKSolver solver(const V7& bias,double margin) const {
        V7 lo=base.lower(),hi=base.upper();
        // Physical AND camera-calibrated branch must fit the workbench limits.
        return IKSolver(cfg.ik, (lo.array()+margin+bias.array()).max(lo.array()+margin),
                       (hi.array()-margin+bias.array()).min(hi.array()-margin));
    }
public:
    WorkbenchBridge(const std::string& config,const std::string& model,const std::string& dir):
        cfg(Config::from_yaml(config,dir)),base(RobotModel::from_yaml(model)) {
        require(base.dof()==7 && cfg.dof==7 && cfg.payload_mass==0,"expected R1-7A with one built-in payload");
        require(std::abs(base.total_payload_mass()-.670)<1.e-8,"unexpected tool payload");
        auto buf=std::make_unique<HostBuffer>();
        host=buf.get();
        core=std::make_unique<ArmController>(cfg,base,std::move(buf),nullptr);
    }
    std::pair<double,V7> enable_native(const M710& a) {
        // Delegate limit handling and reference selection to the unmodified
        // Robotune enable request. Camera biases never enter this code path.
        require(a.allFinite(),"invalid idle feedback");
        auto& c=*core;
        require(!starting && !c.running_,"startup already active");
        const double now=now_s();
        for(int i=0;i<7;++i) {
            require(a(i,3)>=0 && a(i,3)<=.12 && a(i,4)==0 && a(i,6)==0
                && std::abs(a(i,1))<.04 && a(i,7)<cfg.control.temp_fault_c &&
                a(i,8)<cfg.control.temp_fault_c && a(i,9)>43. && a(i,9)<52.,
                "startup: invalid idle feedback");
            auto& f=c.fb_[i];
            f.valid=true;f.stamp=now-a(i,3); f.q=a(i,0); f.dq=a(i,1); f.tau=a(i,2);
            f.mode=0;f.error=0;
        }
        origin=a.col(0);
        c.state_=ArmState::IDLE;c.motion_=MotionMode::NONE;c.q_=origin;
        c.traj_.reset();c.pending_recovery_.reset();
        c.cfg_.control.startup_recovery_margin=cfg.control.startup_recovery_margin;
        std::string why;
        const bool ok=c.enable(&why);
        if(!ok)throw std::runtime_error(why);
        active=true; starting=true; stopped_start=false; recovery_clock=0.;
        if(c.pending_recovery_)return {c.pending_recovery_->duration(),V7(c.pending_recovery_->end().q)};
        return {0.,origin};
    }
    std::pair<double,V7> retry_held(const M710& a) {
        auto& c=*core;
        require(active && stopped_start && !starting && !c.running_ && !c.faults_
            && c.state_==ArmState::ENABLED && c.motion_==MotionMode::HOLD && a.allFinite(),
            "not a paused startup hold");
        for(int i=0;i<7;++i)
            require(a(i,3)>=0 && a(i,3)<=.12 && a(i,4)==1 && a(i,5)==0 && a(i,6)==0
                && std::abs(a(i,1))<.04 && a(i,7)<cfg.control.temp_fault_c &&
                a(i,8)<cfg.control.temp_fault_c && a(i,9)>43. && a(i,9)<52.,
                "recovery requires stationary powered feedback");
        const V7 q=a.col(0);
        const double m=cfg.control.startup_recovery_margin;
        require((q.array()>=base.lower().array()-m).all() && (q.array()<=base.upper().array()+m).all(),
                "outside recovery range");
        const VecN inside=q.cwiseMax(c.lo_).cwiseMin(c.hi_);
        // Same native joint-line planner and bounds as Robotune recovery.
        // Keep powered gravity/stiffness, drive feedback and faults intact.
        if((inside-q).cwiseAbs().maxCoeff()>1e-6)
            c.pending_recovery_=plan_joint_line(q,inside,.25*c.vmax_,.25*c.amax_,.25*c.jmax_,0,1);
        origin=q;c.q_=c.q_ref_=c.hold_q_=q;
        c.dq_ref_.setZero();c.ddq_ref_.setZero();c.filter_.reset(q);c.reset_integral();
        c.cfg_.control.startup_recovery_margin=m;
        starting=true;stopped_start=false;recovery_clock=0.;
        return {c.pending_recovery_?c.pending_recovery_->duration():0.,V7(inside)};
    }
    bool recovering() const {return starting;}
    void hold_checked(const V7& q) {
        auto& c=*core;
        require(active && !c.faults_ && q.allFinite() &&
            (q.array()>=base.lower().array()-.2).all() && (q.array()<=base.upper().array()+.2).all(),
            "startup hold invalid");
        c.traj_.reset();c.pending_recovery_.reset();
        c.motion_=MotionMode::HOLD; c.state_=ArmState::ENABLED;
        c.q_ref_=q;c.dq_ref_.setZero();c.ddq_ref_.setZero();
        c.reset_integral();starting=false;stopped_start=true;
        // Pausing inside a permitted startup band can leave the measured pose
        // outside the nominal soft limit. Permit only this exact stationary hold.
        c.cfg_.control.startup_recovery_margin=ControlConfig{}.startup_recovery_margin;
    }
    void reset(const V7& q, bool ramp, bool gravity_ramp, bool teach) {
        auto& c=*core;
        require(q.allFinite() && (q.array()>=base.lower().array()).all() &&
                (q.array()<=base.upper().array()).all(),"enable outside configured joint range");
        starting=false;stopped_start=false;
        c.cfg_.control.startup_recovery_margin=0.;
        c.state_=teach?ArmState::TEACH:ArmState::ENABLED;
        c.motion_=teach?MotionMode::NONE:MotionMode::HOLD;
        c.q_=c.q_ref_=c.hold_q_=q;
        c.dq_ref_.setZero(); c.ddq_ref_.setZero();
        c.twist_.setZero(); c.twist_target_.setZero(); c.twist_idle_t_=0;
        c.teach_v_.setZero(); c.teach_kd_=cfg.teach.kd_max;
        c.stiff_ramp_=ramp?0.:(active?c.stiff_ramp_:1.);
        c.grav_ramp_=gravity_ramp?0.:(active?c.grav_ramp_:1.);
        c.reset_integral(); c.track_t_=0; c.mode_drop_t_.fill(0);
        c.faults_=0; c.fault_msg_.clear();
        c.traj_.reset(); c.pending_recovery_.reset(); c.filter_.reset(q);
        c.motion_open_=false;
        active=true;
    }
    // feedback columns: q, dq, tau, age_s, mode, timeout, error, winding, driver, voltage
    M75 step(const M710& a,const M37& sample,double now,double dt,bool moving,
             bool protect,const Eigen::VectorXd& twist) {
        require(active && a.allFinite() && sample.allFinite() && std::isfinite(now)
            && dt>0 && dt<=.05,"invalid controller input");
        auto& c=*core;
        require(!c.faults_ && !c.running_, "Robotune fault or conflicting loop");
        for(int i=0;i<7;++i) {
            require(a(i,3)>=0 && a(i,3)<=.12 && (a(i,4)==0 || a(i,4)==1) &&
                a(i,6)>=0 && a(i,6)<=4294967295. && std::abs(a(i,7))<1000 &&
                std::abs(a(i,8))<1000, "invalid/expired motor sample");
            auto& f=host->input[i];
            f.valid=true; f.stamp=now-a(i,3); ++f.count;
            f.q=a(i,0); f.dq=a(i,1); f.tau=a(i,2); f.mode=uint8_t(a(i,4));
            f.timeout=a(i,5)!=0; f.error=uint32_t(a(i,6)); f.temp_winding=int(a(i,7));
            f.temp_driver=int(a(i,8)); f.voltage=a(i,9);
        }
        const bool teach=c.state_==ArmState::TEACH;
        // Do not let hold integration accumulate against a plug or a blocked axis.
        c.cfg_.control.ki=protect?0.:cfg.control.ki;
        if (protect) c.reset_integral();
        if (!teach && !starting) {
            const V7 q=sample.row(0).transpose();
            if(stopped_start) {
                require(!moving && !twist.size() && (q-c.q_ref_).norm()<1.e-9,
                        "startup stopped, hold only");
            } else require((q.array()>=base.lower().array()-1e-10).all() &&
                    (q.array()<=base.upper().array()+1e-10).all(),"reference exceeds joint range");
            if (twist.size()) {
                require(twist.size()==6 && twist.allFinite(),"invalid twist");
                c.motion_=MotionMode::CART_VEL;
                c.twist_target_=twist; c.twist_stamp_=now;
                c.traj_.reset();
            } else if(moving) {
                ref->ref.q=q; ref->ref.dq=sample.row(1).transpose(); ref->ref.ddq=sample.row(2).transpose();
                require((ref->ref.dq.cwiseAbs().array()<=cfg.limits.joint_vel.array()+1e-7).all()
                    && (ref->ref.ddq.cwiseAbs().array()<=cfg.limits.joint_acc.array()+1e-7).all(),
                    "reference exceeds joint velocity/acceleration");
                c.motion_=MotionMode::TRAJECTORY; c.traj_=ref; c.traj_t0_=now;
            } else {
                c.q_ref_=q; c.motion_=MotionMode::HOLD; c.traj_.reset();
            }
        }
        auto before=host->cycles;
        if(starting) {
            // Same real feedback ages, with a bounded local trajectory clock.
            recovery_clock+=dt;
            for(int j=0;j<7;++j)host->input[j].stamp=recovery_clock-a(j,3);
            c.tick(recovery_clock,dt);
            if(!c.pending_recovery_ && c.motion_==MotionMode::HOLD && c.stiff_ramp_>=1.) {
                starting=false;
                c.cfg_.control.startup_recovery_margin=0.;
            }
        } else c.tick(now,dt);
        if(c.faults_ || host->cycles!=before+1){
            active=false;
            throw std::runtime_error("Robotune: "+c.fault_msg_);
        }
        M75 result;
        for(int i=0;i<7;++i) {
            auto& v=host->output[i];
            require(v.mode==1,"invalid command mode");
            result.row(i)<<v.q,v.dq,v.tau,v.kp,v.kd;
        }
        require(result.allFinite(),"invalid Robotune output");
        return result;
    }
    M47 state() const {
        M47 m;
        m.row(0)=core->q_ref_.transpose(); m.row(1)=core->dq_ref_.transpose();
        m.row(2)=core->ddq_ref_.transpose(); m.row(3)=core->integ_.transpose();
        return m;
    }
    Eigen::Matrix4d fk(const V7& q,const Eigen::Matrix4d& tool) const {
        require(q.allFinite(),"invalid joint position");
        return (base.flange_pose(q)*frame(tool)).matrix();
    }
    V7 solve(const V7& seed,const V7& bias,const Eigen::Matrix4d& tcp,
             const Eigen::Matrix4d& goal,double margin) const {
        require(seed.allFinite()&&bias.allFinite()&&margin>=.02,"invalid IK input");
        auto model=base;model.set_tcp(frame(tcp));
        auto s=solver(bias,margin).solve(model,frame(goal),seed+bias,100,1e-7,1e-6);
        if(!s.ok)throw std::runtime_error(s.msg);
        return s.q-bias;
    }
    Mat batch_fk(const Mat& rows,const V7& bias,const Eigen::Matrix4d& tool) const {
        require(rows.cols()==7 && rows.rows()<=15000 && rows.allFinite() && bias.allFinite(),"bad FK samples");
        const auto fixed=frame(tool);
        Mat out(rows.rows(),12);
        parallel_samples(rows.rows(),42,[&](int i){
            V7 q=rows.row(i).transpose()+bias;
            Iso3 t=base.flange_pose(q)*fixed;
            out.block<1,3>(i,0)=t.translation().transpose();
            for(int k=0;k<3;++k)out.block<1,3>(i,3+3*k)=t.linear().col(k).transpose();
        });
        return out;
    }
    Mat branches(const Mat& seeds,const V7& bias,const Eigen::Matrix4d& tool,
                 const Eigen::Matrix4d& end,const Eigen::Matrix4d& hover,double margin,bool both) const {
        require(seeds.cols()==7 && seeds.rows()<=256 && seeds.allFinite() && bias.allFinite()
            && margin>=.02,"bad IK samples");
        RobotModel model=base;model.set_tcp(frame(tool));
        const auto ik=solver(bias,margin);
        const Iso3 e=frame(end),p=frame(hover);
        Mat out=Mat::Constant(seeds.rows(),14,std::numeric_limits<double>::quiet_NaN());
        parallel_samples(seeds.rows(),2,[&](int i){
            V7 q=seeds.row(i).transpose()+bias;
            const auto first=ik.solve(model,e,q,100,1e-7,1e-6);
            if (!first.ok)return;
            if(both){
                const auto other=ik.solve(model,p,first.q,100,1e-7,1e-6);
                if(!other.ok)return;
                out.block<1,7>(i,7)=(other.q-bias).transpose();
            }
            out.block<1,7>(i,0)=(first.q-bias).transpose();
        });
        return out;
    }
    int path_check(const Mat& path,const V7& bias) const {
        if(path.cols()!=7 || path.rows()<2 || path.rows()>15000 || !path.allFinite() || !bias.allFinite())return 1;
        const V7 lo=base.lower().array()+2.*M_PI/180.;
        const V7 hi=base.upper().array()-2.*M_PI/180.;
        RobotModel model=base;
        model.set_tcp(make_iso(cfg.tcp_xyz,cfg.tcp_rpy));
        std::atomic<int> reason{0};
        parallel_samples(path.rows(),24,[&](int i){
            if(reason.load(std::memory_order_relaxed))return;
            if(i && (path.row(i)-path.row(i-1)).cwiseAbs().maxCoeff()>=3.2*M_PI/180.){
                reason.store(2);return;
            }
            V7 q=path.row(i).transpose();
            for(int k=0;k<2;++k){
                if(k)q+=bias;
                if((q.array()<=lo.array()).any() || (q.array()>=hi.array()).any()){
                    reason.store(3);return;
                }
                const auto j=model.jacobian(q);
                // J J^T - sigma^2 I is positive definite iff every singular
                // value exceeds sigma. Same threshold as verify_paper_trace.
                Mat6 h=j*j.transpose();
                h.diagonal().array()-=.029*.029+1e-14;
                Eigen::LLT<Mat6> chol(h);
                if(!h.allFinite() || chol.info()!=Eigen::Success){reason.store(4);return;}
            }
        });
        return reason.load();
    }
    // Bounded impedance relief in the transverse plane. An orthogonal
    // projection in the Kp-weighted space removes energy from position PD.
    // The axial position reference, grip and axial torque projection remain
    // unchanged. No integral or learned force is added.
    V7 lateral_relief(const V7& q,const V7& bias,const Eigen::Matrix4d& tcp,
                      const Vec3& n,const M75& packet,double gain) const {
        V7 zero=V7::Zero();
        if(!q.allFinite() || !bias.allFinite() || !n.allFinite() || !packet.allFinite() ||
           gain<=0 || gain>.28 || std::abs(n.norm()-1.)>1.e-6 ||
           packet.col(3).minCoeff()<20.)return zero;
        auto model=base;model.set_tcp(frame(tcp));
        const auto j=model.jacobian(q+bias);
        const Eigen::Matrix<double,3,7> linear=j.topRows(3);
        V7 root=packet.col(3).cwiseSqrt(), e=packet.col(0)-q;
        const Vec3 delta=linear*e;
        const Vec3 lateral=delta-n*(n.dot(delta));
        if (lateral.norm()<.00006 || lateral.norm()>.005)return zero;
        Eigen::Matrix<double,5,7> A;
        A.topRows(3)=j.bottomRows(3)*root.cwiseInverse().asDiagonal();
        A.row(3)=n.transpose()*linear*root.cwiseInverse().asDiagonal();
        A.row(4)=n.transpose()*linear*root.asDiagonal();
        for(int k=0;k<5;++k){
            const double len=A.row(k).norm();if(len<1.e-10)return zero;A.row(k)/=len;
        }
        const Eigen::Matrix<double,5,5> g=A*A.transpose();
        Eigen::LDLT<Eigen::Matrix<double,5,5>> ldlt(g);
        if(ldlt.info()!=Eigen::Success || ldlt.vectorD().minCoeff()<1.e-8)return zero;
        const V7 raw=root.cwiseProduct(e);
        const V7 residual=raw-A.transpose()*ldlt.solve(A*raw);
        V7 relief=-gain*root.cwiseProduct(residual);
        if(!relief.allFinite() || relief.dot(e)>0.)return zero;
        const Vec3 effect=linear*relief.cwiseQuotient(packet.col(3));
        if (effect.dot(lateral)>=0 || std::abs(n.dot(effect))>1e-8 ||
            std::abs(n.dot(linear*relief))>1e-8)return zero;
        double scale=std::min(1.,.00025/std::max(1e-12,effect.norm()));
        for(int i=0;i<7;++i){
            const double room=std::max(0.,cfg.control.tau_ff_max[i]-std::abs(packet(i,2)));
            scale=std::min(scale,std::min(.08,room)/std::max(1.e-12,std::abs(relief[i])));
        }
        return scale*relief;
    }
    Mat line(const V7& start,const V7& bias,const Eigen::Matrix4d& tool,
             const Eigen::Matrix4d& goal,double margin,double speed,double linear,double angular,
             double minimum) const {
        require(start.allFinite() && bias.allFinite() && speed>=.001 && linear>=.0001 &&
                angular>=.001 && minimum>=0. && minimum<60. && margin>=.02,"invalid MoveL input");
        auto model=base;model.set_tcp(frame(tool));
        Iso3 x=frame(goal);
        require((model.fk(start+bias).translation()-x.translation()).norm()<1.8,
            "MoveL distance outside workspace");
        auto cart=core->cart_limits();
        cart.lin_vel=std::min(cart.lin_vel,linear);cart.ang_vel=std::min(cart.ang_vel,angular);
        double h=1./cfg.control.rate_hz;
        auto path=plan_cartesian_line(model,solver(bias,margin),start+bias,x,cart,
            cfg.limits.joint_vel.cwiseMin(speed),cfg.limits.joint_acc,h,minimum,1.);
        if(!path.ok)throw std::runtime_error(path.msg);
        const auto& nodes=path.traj->positions();
        Mat q(nodes.size(),7);
        for (size_t i=0;i<nodes.size();++i)q.row(i)=(nodes[i]-bias).transpose();
        return q;
    }
    Mat joint(const V7& a,const V7& b,double speed,double minimum) const {
        require(a.allFinite() && b.allFinite() && speed>=.001 && minimum>=0. && minimum<60. &&
            (a-b).cwiseAbs().maxCoeff()<7.,"invalid MoveJ input");
        auto tr=plan_joint_line(a,b,cfg.limits.joint_vel.cwiseMin(speed),cfg.limits.joint_acc,
                                cfg.limits.joint_jerk,minimum,1.);
        const int n=std::max(1,(int)std::ceil(tr->duration()*cfg.control.rate_hz));
        Mat q(n+1,7);
        for(int i=0;i<=n;++i)q.row(i)=tr->sample(tr->duration()*i/n).q.transpose();
        return q;
    }
    V7 gravity(const V7& q) const { return base.gravity_torque(q); }
    V7 dynamics(const V7& q,const V7& v,const V7& a) const { return base.rnea(q,v,a,false); }
    py::dict params() const {
        auto p=core->tuning();
        py::dict d;
        d["kp"]=V7(p.kp); d["kd"]=V7(p.kd); d["ki"]=p.ki;
        d["inertia_ff_ratio"]=p.inertia_ff_ratio; d["friction_ff_ratio"]=p.friction_ff_ratio;
        d["gravity_ratio"]=p.gravity_ratio; d["tau_ff_max"]=V7(p.tau_ff_max); d["lead_limit"]=p.lead_limit;
        d["integral_limit_nm"]=p.integral_limit_nm;d["integral_settle_s"]=p.integral_settle_s;
        d["coulomb"]=V7(p.friction_coulomb);d["viscous"]=V7(p.friction_viscous);d["v_eps"]=p.friction_v_eps;
        d["kd_min"]=V7(p.teach_kd_min);d["kd_max"]=V7(p.teach_kd_max);d["v_ref"]=p.teach_v_ref;
        d["kd_alpha"]=p.teach_kd_alpha;d["friction_comp_ratio"]=p.teach_friction_comp_ratio;
        d["joint_vel"]=V7(p.joint_vel);d["joint_acc"]=V7(p.joint_acc);d["joint_jerk"]=V7(p.joint_jerk);
        d["lo"]=V7(base.lower()); d["hi"]=V7(base.upper());d["mass"]=base.total_payload_mass();
        d["rate_hz"]=cfg.control.rate_hz;
        d["sdk_limit_margin"]=cfg.control.limit_margin;
        d["sdk_recovery_margin"]=cfg.control.startup_recovery_margin;
        return d;
    }
    // Offline simulator helper. The controller never calls this function.
    M37 integrate(V7 q,V7 v,const M75& cmd,double period,double scale,const V7& bias) const {
        require(period>0 && period<=.05 && scale>=0 && scale<=5 && q.allFinite() &&
                v.allFinite() && cmd.allFinite() && bias.allFinite(),"invalid offline simulation");
        const int count=std::max(1,int(std::ceil(period/.0002)));
        const double h=period/count;
        auto settings=cfg.sim;
        settings.friction_scale=scale;
        SimArmTransport plant(base,settings,cfg.friction);
        plant.set_state(q,v);
        plant.set_external_torque(bias,-1.);
        JointCommands c{};
        for(int j=0;j<7;++j)c[j]={1,cmd(j,0),cmd(j,1),cmd(j,2),cmd(j,3),cmd(j,4)};
        plant.send(c);
        for(int i=0;i<count;++i)plant.integrate(h);
        M37 result;
        result.row(0)=plant.q_.transpose();result.row(1)=plant.dq_.transpose();result.row(2)=plant.tau_motor_.transpose();
        return result;
    }
};
}
PYBIND11_MODULE(_robotune_rt,m) {
    using namespace robotune;
    using B=WorkbenchBridge;
    using offline=py::call_guard<py::gil_scoped_release>;
    py::class_<B>(m,"Core")
      .def(py::init<const std::string&,const std::string&,const std::string&>())
      .def("enable_native",&B::enable_native).def("recovering",&B::recovering)
      .def("retry_held",&B::retry_held).def("hold_checked",&B::hold_checked)
      .def("reset",&B::reset).def("step",&B::step).def("state",&B::state).def("params",&B::params)
      .def("fk",&B::fk).def("solve",&B::solve,offline()).def("line",&B::line,offline())
      .def("batch_fk",&B::batch_fk,offline()).def("branches",&B::branches,offline())
      .def("path_check",&B::path_check,offline()).def("lateral_relief",&B::lateral_relief)
      .def("joint",&B::joint,offline()).def("gravity",&B::gravity).def("dynamics",&B::dynamics)
      .def("integrate",&B::integrate,offline());
}
