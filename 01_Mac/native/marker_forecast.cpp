#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>

namespace {
using Vec = std::array<double, 3>;
using Mat = std::array<Vec, 3>;
using Twist = std::array<double, 6>;
constexpr Mat identity{{{1,0,0},{0,1,0},{0,0,1}}};

Vec add(Vec a, const Vec& b) {
    for (int i=0; i<3; ++i) a[i]+=b[i];
    return a;
}
Vec scale(Vec a,double s) {
    for (double& v:a) v*=s;
    return a;
}
Vec sub(const Vec& a,const Vec& b) {return add(a,scale(b,-1));}
double dot(const Vec& a,const Vec& b) {return a[0]*b[0]+a[1]*b[1]+a[2]*b[2];}
Vec cross(const Vec& a,const Vec& b) {
    return {a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]};
}
Mat transpose(const Mat& a) {
    Mat r{};
    for(int i=0;i<3;++i) for(int j=0;j<3;++j) r[i][j]=a[j][i];
    return r;
}
Vec mul(const Mat& a,const Vec& b) {
    return {dot(a[0],b),dot(a[1],b),dot(a[2],b)};
}
Mat mul(const Mat& a,const Mat& b) {
    const Mat bt=transpose(b);
    Mat r{};
    for(int i=0;i<3;++i) for(int j=0;j<3;++j) r[i][j]=dot(a[i],bt[j]);
    return r;
}
Mat rotate(const Vec& axis,double theta) {
    const double c=std::cos(theta),s=std::sin(theta);
    Mat m{};
    for(int i=0;i<3;++i) for(int j=0;j<3;++j)
        m[i][j]=c*identity[i][j]+(1-c)*axis[i]*axis[j];
    m[0][1]-=s*axis[2]; m[0][2]+=s*axis[1];
    m[1][0]+=s*axis[2]; m[1][2]-=s*axis[0];
    m[2][0]-=s*axis[1]; m[2][1]+=s*axis[0];
    return m;
}

struct Pose { Mat r; Vec p; };

Pose load_pose(const double* raw) {
    Pose p{};
    for(int i=0;i<3;++i) for(int j=0;j<3;++j) p.r[i][j]=raw[i*3+j];
    for(int i=0;i<3;++i) p.p[i]=raw[9+i];
    return p;
}
Pose compose(const Pose& a,const Pose& b) {
    return {mul(a.r,b.r),add(a.p,mul(a.r,b.p))};
}

Vec log_rotation(const Mat& r) {
    Vec sine = {.5*(r[2][1]-r[1][2]),.5*(r[0][2]-r[2][0]),.5*(r[1][0]-r[0][1])};
    const double s=std::sqrt(dot(sine,sine));
    const double c=.5*(r[0][0]+r[1][1]+r[2][2]-1.);
    if(c<-.995) return {NAN,NAN,NAN}; // Refer near-pi logarithms to Pinocchio.
    return s>1e-10?scale(sine,std::atan2(s,c)/s):sine;
}
Twist log_pose(const Pose& p) {
    const Vec w=log_rotation(p.r);
    const double theta2=dot(w,w);
    double coefficient=1./12.+theta2/720.;
    if (theta2>1e-5) {
        const double half=.5*std::sqrt(theta2);
        coefficient=(1.-half/std::tan(half))/theta2;
    }
    const Vec wp=cross(w,p.p);
    const Vec v=add(sub(p.p,scale(wp,.5)),scale(cross(w,wp),coefficient));
    return {v[0],v[1],v[2],w[0],w[1],w[2]};
}

template<int n>
bool factor(double (&matrix)[n][n]) {
    for(int i=0;i<n;++i) {
        for(int j=0;j<=i;++j) {
            double value=matrix[i][j];
            for(int k=0;k<j;++k) value-=matrix[i][k]*matrix[j][k];
            if(i==j) {
                if (!(value>1e-13)) return false;
                matrix[i][j]=std::sqrt(value);
            } else {
                matrix[i][j]=value/matrix[j][j];
            }
        }
    }
    return true;
}
}

// Return a positive row count on success, zero to use the original solver,
// and -1 when the Python poll callback requests cancellation.
extern "C" int marker_forecast_native(
    const double* packed_frames,const double* packed_axes,const double* initial,
    const double* packed_target,const double* low,const double* high,const double* soft_low,
    const double* soft_high,const double* rest,const double* settings,
    int capacity,int (*poll)(),double* output) {
    std::array<Pose,8> frames{};
    std::array<Vec,7> axes{};
    std::array<double,7> q{};
    for(int i=0;i<8;++i) frames[i]=load_pose(packed_frames+12*i);
    for(int i=0;i<7;++i) {
        axes[i]={packed_axes[3*i],packed_axes[3*i+1],packed_axes[3*i+2]};
        q[i]=initial[i];
    }
    const auto target=load_pose(packed_target);
    const double limit_step=settings[0], floor=settings[1], damping=settings[2],
        posture=settings[3], weight_position=settings[4], weight_rotation=settings[5];
    constexpr double derivative_step=0.00001;
    for(int sample=0;sample<capacity;++sample) {
        if (sample%12==0 && poll()) return -1;
        Pose pose{identity,{0,0,0}};
        std::array<Vec,7> origin{}, direction{};
        for(int i=0;i<7;++i) {
            if (!(q[i]>low[i] && q[i]<high[i] && q[i]>=soft_low[i]+1e-4 && q[i]<=soft_high[i]-1e-4))
                return 0;
            pose=compose(pose,frames[i]);
            origin[i]=pose.p;
            direction[i]=mul(pose.r,axes[i]);
            pose.r=mul(pose.r,rotate(axes[i],q[i]));
        }
        pose=compose(pose,frames[7]);
        if(pose.p[2]<floor) return 0;
        std::memcpy(output+sample*7,q.data(),7*sizeof(double));
        const Mat inv=transpose(pose.r);
        const Vec difference=sub(target.p,pose.p);
        const Pose relative{mul(inv,target.r),mul(inv,difference)};
        const Twist error=log_pose(relative);
        if(!std::isfinite(error[5])) return 0;
        const double angular2=error[3]*error[3]+error[4]*error[4]+error[5]*error[5];
        constexpr double angle=.25*3.14159265358979323846/180.;
        if(dot(difference,difference)<=2.5e-7 && angular2<=angle*angle) return sample+1;
        double jac[6][7]{};
        for(int j=0;j<7;++j) {
            const Vec v=mul(inv,cross(direction[j],sub(pose.p,origin[j])));
            const Vec w=mul(inv,direction[j]);
            for(int k=0;k<3;++k) {jac[k][j]=v[k]; jac[k+3][j]=w[k];}
        }
        // Certify the original damping branch (s_min > .02) by Cholesky.
        double gram[6][6]{};
        for(int i=0;i<6;++i) for(int j=0;j<=i;++j) {
            for(int k=0;k<7;++k) gram[i][j]+=jac[i][k]*jac[j][k];
            if(i==j) gram[i][j]-=.0200001*.0200001;
        }
        if(!factor(gram)) return 0;
        double weighted[6][7]{};
        for(int column=0;column<6;++column) {
            Vec unit{};
            unit[column%3]=1.;
            Pose plus=relative,minus=relative;
            if(column<3) {
                plus.p=sub(relative.p,scale(unit,derivative_step));
                minus.p=add(relative.p,scale(unit,derivative_step));
            } else {
                const Mat a=rotate(unit,-derivative_step),b=transpose(a);
                plus={mul(a,relative.r),mul(a,relative.p)};
                minus={mul(b,relative.r),mul(b,relative.p)};
            }
            const Twist ep=log_pose(plus),em=log_pose(minus);
            for(int row=0;row<6;++row) {
                const double w=row<3?weight_position:weight_rotation;
                const double derivative=(em[row]-ep[row])*w/(2.*derivative_step);
                for(int j=0;j<7;++j) weighted[row][j]+=derivative*jac[column][j];
            }
        }
        double h[7][7]{}, rhs[7]{}, error_norm=0.;
        Twist e=error;
        for(int row=0;row<6;++row) {
            e[row]*=row<3?weight_position:weight_rotation;
            error_norm+=e[row]*e[row];
        }
        for(int i=0;i<7;++i) {
            rhs[i]=posture*(rest[i]-q[i]);
            for(int row=0;row<6;++row) rhs[i]+=weighted[row][i]*e[row];
            for(int j=0;j<=i;++j) {
                for(int row=0;row<6;++row) h[i][j]+=weighted[row][i]*weighted[row][j];
            }
            h[i][i]+=posture+damping*(1.+error_norm);
        }
        if(!factor(h)) return 0;
        for(int i=0;i<7;++i) {
            for(int j=0;j<i;++j) rhs[i]-=h[i][j]*rhs[j];
            rhs[i]/=h[i][i];
        }
        for(int i=6;i>=0;--i) {
            for(int j=i+1;j<7;++j) rhs[i]-=h[j][i]*rhs[j];
            rhs[i]/=h[i][i];
        }
        for(int i=0;i<7;++i) {
            if(!(rhs[i]>=.5*(soft_low[i]-q[i])+1e-9 && rhs[i]<=.5*(soft_high[i]-q[i])-1e-9))
                return 0; // The bounded Pink solve owns every active bound.
            q[i]+=std::clamp(rhs[i],-limit_step,limit_step);
        }
    }
    return 0;
}

// Form conservative pass candidates without allocating a (samples,pairs,3)
// tensor. Iterate in frame order so the input and output are contiguous.
extern "C" void marker_aabb_candidates(const double* centers,const double* extents,
    const int* pair_ids,const double* thresholds,int frames,int shapes,int pairs,
    unsigned char* active) {
    for (int f=0; f<frames; ++f) {
        const double* c=centers+3*f*shapes;
        const double* e=extents+3*f*shapes;
        for (int pair=0; pair<pairs; ++pair) {
            const int a=3*pair_ids[2*pair], b=3*pair_ids[2*pair+1];
            double sum=0.;
            for (int d=0; d<3; ++d) {
                const double gap=std::max(0.,std::abs(c[a+d]-c[b+d])-e[a+d]-e[b+d]);
                sum+=gap*gap;
            }
            active[f*pairs+pair]=sum<=thresholds[pair];
        }
    }
}
