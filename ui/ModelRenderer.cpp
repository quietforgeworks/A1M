// Private, deterministic CPU rendering of the A2244/USB-C visual estimate.
// millimetres; no connection with the control queue or any hardware client.
#include <algorithm>
#include <vector>
#include <cmath>
#include <cstdint>
#include <array>
#include <limits>
#include <unordered_map>
#include <memory>
#include <cstring>

namespace {
struct P {
    double x=0,y=0,z=0;
    P operator+(P a) const {return {x+a.x,y+a.y,z+a.z};}
    P operator-(P a) const {return {x-a.x,y-a.y,z-a.z};}
    P operator*(double k) const {return {x*k,y*k,z*k};}
    double dot(P a)const{return x*a.x+y*a.y+z*a.z;}
    P cross(P a)const{return {y*a.z-z*a.y,z*a.x-x*a.z,x*a.y-y*a.x};}
    P unit()const{return *this*(1./std::max(1e-10,std::sqrt(dot(*this))));}
};
constexpr double pi=3.141592653589793;
double clamp01(double u){return std::max(0.,std::min(1.,u));}
struct V {P p,n;};
using Ring=std::vector<V>;
struct Frame {
    P base={0,0,0},x={1,0,0},y={0,1,0},z={0,0,1};
    P rot(P p)const{return x*p.x+y*p.y+z*p.z;}
    P pos(P p)const{return base+rot(p);}
};
struct Scene;
bool drawCloseJaws(Scene& scene,const Frame& pad,double opening);
constexpr double padReference=137.; // millimetres along Dex1_base X
constexpr double fingerFront=143.2584; // most distal vertex in bundled geometry
constexpr double bodyWidth=42.25,bodyDepth=27.10,insetWidth=.98;
constexpr double insertWidth=bodyWidth-2*insetWidth,insertDepth=bodyDepth-2*insetWidth;
struct Scene {
    const int w,h;
    uint8_t* img;
    std::vector<float> z;
    P right,up,view;
    P light={-.38,-.41,.828};
    Frame frame;
    double scale,cx,cy;
    P tip,shadow;
    bool ghost;
    bool unregisteredGrip=false;
    int samplesPerCorner=12;
    Scene(int w,int h,uint8_t* img,double yaw,double pitch,P tip,bool ghost,bool world=false):
      w(w),h(h),img(img),z(w*h,-1.e6f),tip(tip),ghost(ghost) {
        uint32_t palette[256];
        for(int k=0;k<256;k++){
            auto gray=[&](int a,int b){return uint32_t(a+(b*k+127)/255);};
            palette[k]=gray(world?12:13,world?25:24)|(gray(20,world?33:32)<<8)|
                       (gray(world?31:30,world?45:43)<<16)|0xff000000u;
        }
        for(int j=0;j<h;j++) {
            const double y=double(j)/h-(world?.34:.30);
            const double q=1.-(world?1.29:1.3)*y*y-(world?.32:.46)*y;
            for(int i=0;i<w;i++) {
                const double x=double(i)/w-.48;
                const auto color=palette[int(255.*clamp01(q-(world?1.24:1.3)*x*x))];
                std::memcpy(img+4*(j*w+i),&color,4);
            }
        }
        if(world)return;
        double a=(yaw+29.)*pi/180.,e=(std::clamp(pitch,world ? -24. : -17.,47.)+(world ? 35. : 21.))*pi/180.;
        view={std::sin(a)*std::cos(e),-std::cos(a)*std::cos(e),std::sin(e)};
        right={std::cos(a),std::sin(a),0};up=view.cross(right);
        scale=std::min(w/(61.+std::min(100.,std::hypot(tip.x,tip.y))),
                       h/(59.+std::max(tip.z-7.,0.)*std::cos(e)));
        cx=.5*w-.44*scale*right.dot(tip);
        cy=.545*h+.40*scale*up.dot(tip);
        shadow=tip-light*(std::max(tip.z,0.)/light.z);
    }
    // Pan coordinates are fractions of the rendered image, origin at center.
    // Reproject the 3-D geometry before rasterizing, including the depth buffer.
    void adjustView(double zoom,double panX,double panY){
        cx=(cx-w*.5)*zoom+w*(.5+panX);
        cy=(cy-h*.5)*zoom+h*(.5+panY);
        scale*=zoom;
    }
    void put(int i,P v){
        auto byte=[](double v){return uint8_t(std::clamp(v+.5,0.,255.));};
        img[4*i]=byte(v.x);img[4*i+1]=byte(v.y);img[4*i+2]=byte(v.z);img[4*i+3]=255;
    }
    struct Vert {P q,c;};
    Vert transform(V v,P color,int material) {
        P p=frame.pos(v.p),n=frame.rot(v.n).unit();
        double lam=std::max(0.,n.dot(light));
        const double l=1.-std::abs(n.dot(view)),rim=l*l*l;
        const double k=std::max(0.,n.dot((light+view).unit()));
        const double k2=k*k,k4=k2*k2,k8=k4*k4,k16=k8*k8;
        const double spec=material==2?k16*k16*k8*k2:k16*k4*k2*k;
        P c=color*(.675+.315*lam+.105*n.z+.055*n.x);
        c=c+P{1,1,1}*((material==2?120:material==3?22:14)*spec+(material==3?22:6)*rim);
        if(material==2){
            double r=std::sin(7.*n.dot(right)+.44),reflect=r*r;
            c=c*(.75+.48*reflect)+P{14,17,23};
        }
        if(material==3) c=c+P{8,12,17}*std::max(0.,n.z);
        if(material==4){
            c=c*(.86+.14*clamp01(v.p.z/12.));
            if(ghost)c=c*.84+P{19,30,38};
        }
        if(material==5) c=c*clamp01(.95+p.z*.12);
        return {{cx+scale*right.dot(p),cy-scale*up.dot(p),view.dot(p)},c};
    }
    void tri(Vert a,Vert b,Vert c,int mat){
        P u=b.q-a.q,v=c.q-a.q;
        double det=u.x*v.y-u.y*v.x;
        if(std::abs(det)<1.e-5)return;
        int left=std::max(0,int(std::floor(std::min({a.q.x,b.q.x,c.q.x}))));
        int rightX=std::min(w-1,int(std::ceil(std::max({a.q.x,b.q.x,c.q.x}))));
        int top=std::max(0,int(std::floor(std::min({a.q.y,b.q.y,c.q.y}))));
        int bottom=std::min(h-1,int(std::ceil(std::max({a.q.y,b.q.y,c.q.y}))));
        double ux=v.y/det,uy=-v.x/det,vx=-u.y/det,vy=u.x/det;
        for(int j=top;j<=bottom;j++){
            double s=(left-a.q.x)*ux+(j-a.q.y)*uy,t=(left-a.q.x)*vx+(j-a.q.y)*vy;
            for(int i=left;i<=rightX;i++,s+=ux,t+=vx){
                if(s< -1.e-6||t< -1.e-6||s+t>1.000001)continue;
                double depth=a.q.z+u.z*s+v.z*t;
                int idx=j*w+i;
                if(depth<z[idx])continue;
                z[idx]=float(depth);
                P col=a.c+(b.c-a.c)*s+(c.c-a.c)*t;
                if(mat==1){
                    P point=right*((i-cx)/scale)+up*((cy-j)/scale)+view*depth;
                    P d=point-shadow;
                    double dist=std::max(0.,std::abs(d.x)-3.);
                    double soft=std::max(.9,1.5+.12*std::abs(tip.z));
                    double scale1=.5*(dist*dist+d.y*d.y)/(soft*soft);
                    double shade=scale1<9.?std::exp(-scale1):0.;
                    P off=point-tip;
                    dist=std::max(0.,std::abs(off.x)-3.);
                    double scale2=.16*(dist*dist+off.y*off.y);
                    if(shade>0.||scale2<9.)col=col*(1.-.23*shade-.12*std::exp(-scale2));
                }
                if(mat==6){
                    double value=.045*std::sin((i-cx)*.92)*std::cos((j-cy)*1.28);
                    col=col*(1.+value);
                }
                if(mat==7){
                    // An unresolved finger-to-sleeve transform is drawn as
                    // a translucent reference, never a solid overlap claim.
                    P under={double(img[4*idx]),double(img[4*idx+1]),double(img[4*idx+2])};
                    col=under*.65+col*.35;
                }
                put(idx,col);
            }
        }
    }
    Ring ring(double l,double d,double r,double height,double normal=0.,P off={}) {
        Ring out;out.reserve(4*(samplesPerCorner+1));
        r=std::min({l*.5,d*.5,r});
        for(int j=0;j<4;j++) for(int i=0;i<=samplesPerCorner;i++) {
            double angle=(j+double(i)/samplesPerCorner)*pi*.5;
            P dir={std::cos(angle),std::sin(angle),0.};
            P p={(j==0||j==3?1.:-1.)*(l*.5-r),(j<2?1.:-1.)*(d*.5-r),height};
            out.push_back({p+dir*r+off,dir*std::cos(normal)+P{0.,0.,std::sin(normal)}});
        }
        return out;
    }
    Ring flat(Ring r) {for(auto& v:r)v.n={0.,0.,1.};return r;}
    void strip(const Ring& one,const Ring& two,P color,int material=0) {
        const int n=int(one.size());
        if(n==0||n!=int(two.size()))return;
        auto a=transform(one[n-1],color,material),b=transform(two[n-1],color,material);
        for(int i=0;i<n;i++) {
            auto c=transform(one[i],color,material),d=transform(two[i],color,material);
            tri(a,b,c,material);tri(c,b,d,material);a=c;b=d;
        }
    }
    void cap(const Ring& a,P color,int material=0) {
        if(a.size()<3)return;
        auto at=[&](size_t i){return transform({a[i].p,{0.,0.,1.}},color,material);};
        auto head=at(0),prev=at(1);
        for(size_t j=2;j<a.size();j++) {
            auto point=at(j);
            tri(head,prev,point,material);prev=point;
        }
    }
    void box(double l,double d,double r,double start,double end,P color,int mat,double bevel=.28,P xy={}) {
        auto base=ring(l-2*bevel,d-2*bevel,r-bevel,start,-pi*.5,xy);
        auto lower=ring(l,d,r,start+bevel,0.,xy),upper=ring(l,d,r,end-bevel,0.,xy);
        auto top=ring(l-2*bevel,d-2*bevel,r-bevel,end,pi*.5,xy);
        strip(base,lower,color,mat);strip(lower,upper,color,mat);strip(upper,top,color,mat);
        cap(top,color,mat);cap(base,color*.61,mat);
    }

    void draw(Frame plug,double grip,const Frame* jaw,double opening,const double* marks){
        P datum{};
        if(marks){
            for(int i=0;i<4;i++) datum=datum+P{marks[2*i],marks[2*i+1],0.}*.25;
            if(std::hypot(datum.x,datum.y)>1.5){datum={};marks=nullptr;}
        }
        // The hole remains the origin. Crop changes, marker spacing and the
        // measured hole-to-print bias move the housing about that origin.
        frame.base=datum;
        P shell={232,236,241},ivory={240,243,247},bezel={211,216,224};
        auto low=ring(bodyWidth,bodyDepth,5.,-41.25),high=ring(bodyWidth,bodyDepth,5.,-.8);
        strip(low,high,shell);
        for (int i=1;i<=6;i++){
            double a=i*pi/12.,q=.8*(1.-std::cos(a));
            auto next=ring(bodyWidth-2.*q,bodyDepth-2.*q,5.-q,-.8+.8*std::sin(a),a);
            strip(high,next,ivory);high=next;
        }
        auto face=ring(insertWidth,insertDepth,4.1,.003);
        strip(high,flat(face),{190,197,206});
        auto edge=ring(8.72,2.94,1.47,.003,0.,datum*(-1.));
        strip(flat(face),flat(edge),bezel,1);
        frame.base={};
        edge=ring(8.72,2.94,1.47,.003);
        auto lip=ring(8.34,2.56,1.28,-.14);
        strip(flat(edge),flat(lip),{111,125,138},2);
        auto floor=ring(8.34,2.56,1.28,-6.65);
        strip(lip,floor,{35,41,49},5);cap(floor,{8,10,12});
        box(6.69,.70,.30,-6.62,-1.,{82,92,111},5,.1);
        if(marks){
            for(int i=0;i<4;i++)
                cap(ring(1.5,1.5,.75,.014,0.,{marks[2*i],marks[2*i+1],0.}),{47,51,57});
        }else for(double x:{-1.,1.})for(double y:{-1.,1.})
            cap(ring(1.5,1.5,.75,.014,0.,{16.5*x,y*(x>0?9.25:9.75),0.}),{47,51,57});
        frame=plug;
        connectorBody(ivory);
        box(3.205,3.205,1.6025,21.10,97.,{244,238,230},6,.1);
        if(jaw){
            if(drawCloseJaws(*this,*jaw,opening))return;
            frame=*jaw;
            grip=padReference-fingerFront;
        }
        fallbackJaws(grip,jaw!=nullptr,opening);
    }

    void connectorBody(P ivory){
        // The tubular shell is hollow, open at its front. A 0.1 mm lead-in
        // rolls over a full 8.25 by 2.40 mm shank, partly hidden by the port.
        auto metal=ring(8.25,2.40,1.2,.1),nose=ring(8.05,2.20,1.1,0.,-.72);
        strip(nose,metal,{195,204,212},2);
        strip(metal,ring(8.25,2.4,1.2,6.65),{175,186,196},2);
        auto inner=ring(7.9,2.05,1.025,0.,-.9);
        strip(nose,inner,{128,137,153},2);
        auto inset=ring(7.9,2.05,1.025,.36);
        strip(inner,inset,{108,119,129},2);
        auto openingLip=ring(6.83,1.30,.36,.36);
        strip(flat(inset),flat(openingLip),{55,62,69},5);
        auto recess=ring(6.83,1.30,.36,6.60);
        strip(openingLip,recess,{25,30,36},5);cap(recess,{17,20,24},5);
        // The outer jacket is an engineering estimate. Its visible
        // brightness transition does not give the true grip extension.
        box(10.15,4.45,2.225,6.65,21.15,ivory,4,.39);
    }

    void fallbackJaws(double grip,bool jaw,double opening){
        for (double sign:{-1.,1.}){
            const double t=jaw?.8+40.5*opening:2.30;
            for(int i=0;i<7;i++)
                box(7.3,.55,.18,grip+1.+i*1.22,grip+1.80+i*1.22,{38,45,55},3,.10,{0,sign*(t+.26),0});
            box(9.3,3.65,.88,grip,grip+17.,{39,46,55},3,.45,{0,sign*(t+2.32),0});
            auto lower=ring(9.,3.55,.95,grip+.5,0.,{0,sign*(t+2.35),0.});
            auto upper=ring(14.,9.,1.26,grip+12.,0.,{0,sign*(t+7.32),0.});
            strip(lower,upper,{28,34,42},3);
            strip(upper,ring(14.,9.,1.26,grip+52.,0.,{0,sign*(t+7.32),0.}),{28,34,42},3);
            box(10.,3.3,.95,grip+12.,grip+52.,{24,32,42},3,.31,{0,sign*(t+3.24),0.});
        }
    }
};


// The far view is deliberately independent of the controller. The app supplies
// the existing R1-7A/Dex1 CAD data, the URDF joint parameters and the observed
// world origins. Never use these shaded or decimated meshes for an IK decision.
using Origins = std::array<P,9>;
using Frames = std::array<Frame,12>;
static inline double norm2(P p){return p.dot(p);}
static inline double distance(P p,P q){return std::sqrt(norm2(p-q));}
static inline double sqr(double t){return t*t;}
static inline P normalOr(P n,P fallback){return norm2(n)>1.e-10?n.unit():fallback;}
static inline P perpendicular(P z,P preferred) {
    P e=preferred-z*z.dot(preferred);
    if(norm2(e)<1.e-8) e=z.cross(std::abs(z.z)<.88?P{0.,0.,1.}:P{0.,1.,0.});
    return e.unit();
}
Frame oriented(P origin,P z,P pref) {
    z=normalOr(z,{0.,0.,1.});
    P x=perpendicular(z,pref);
    return {origin,x,z.cross(x),z};
}
static inline P local(const Frame& f,P p){return {f.x.dot(p),f.y.dot(p),f.z.dot(p)};}
static inline P spin(P p,P u,double cosine,double sine){
    return p*cosine+u.cross(p)*sine+u*(p.dot(u)*(1.-cosine));
}
Frame rotate(Frame f,P axis,double angle){
    axis=f.rot(axis).unit();
    const double c=std::cos(angle),s=std::sin(angle);
    f.x=spin(f.x,axis,c,s); f.y=spin(f.y,axis,c,s); f.z=spin(f.z,axis,c,s);
    return f;
}
Frame compose(const Frame& a,const Frame& b) {
    return {a.pos(b.base),a.rot(b.x),a.rot(b.y),a.rot(b.z)};
}

struct CADMesh {
    struct Corner {P sum{};int n=0;int first=-1;};
    using Ids=std::array<int,3>;
    std::vector<V> vertices;
    std::vector<Ids> faces;

    // Cluster subpixel triangles once and preserve hard edges by using multiple
    // normal fans at a shared position. Coordinates here are visual mm only.
    bool load(const uint8_t* bytes,int count,double cell) {
        std::unordered_map<int64_t,int> map;
        std::vector<Corner> nodes;std::vector<Ids> raw;
        map.reserve(count/4);nodes.reserve(count/5);raw.reserve(count/3);
        for(int i=0;i<count;i+=3) {
            Ids tri;
            for(int k=0;k<3;k++){
                float p[3];
                std::memcpy(p,bytes+12*(i+k),12);
                P v={1000.*p[0],1000.*p[1],1000.*p[2]};
                if(!std::isfinite(norm2(v))||norm2(v)>250000.)return false;
                auto key=[&](double t)->int64_t{return int64_t(std::llround(t/cell))+4096;};
                int64_t hash=(key(v.x)<<30)|(key(v.y)<<15)|key(v.z);
                auto it=map.emplace(hash,(int)nodes.size());
                if(it.second)nodes.emplace_back();
                int id=it.first->second;tri[k]=id;
                nodes[id].sum=nodes[id].sum+v;nodes[id].n++;
            }
            if(tri[0]!=tri[1]&&tri[0]!=tri[2]&&tri[1]!=tri[2])raw.push_back(tri);
        }
        for(auto& node:nodes)node.sum=node.sum*(1./node.n);
        std::vector<int> next;
        next.reserve(nodes.size()*2);vertices.reserve(nodes.size()*2);faces.reserve(raw.size());
        for(auto tri:raw){
            P a=nodes[tri[0]].sum,b=nodes[tri[1]].sum,c=nodes[tri[2]].sum;
            P normal=(b-a).cross(c-a);
            const double area=norm2(normal);
            if(area<1.e-7)continue;
            normal=normal*(1./std::sqrt(area));
            for(int& i:tri){
                auto& node=nodes[i];int j=node.first;
                while(j>=0) {
                    P n=vertices[j].n;
                    if(n.dot(normal)>.78*std::sqrt(norm2(n)))break;
                    j=next[j];
                }
                if(j<0){
                    j=(int)vertices.size();vertices.push_back({node.sum,normal});
                    next.push_back(node.first);node.first=j;
                } else vertices[j].n=vertices[j].n+normal;
                i=j;
            }
            faces.push_back(tri);
        }
        for(auto& v:vertices)v.n=v.n.unit();
        return !faces.empty();
    }
};

struct CAD {
    struct Link {Frame origin{};P axis{};int parent=-1;CADMesh mesh;};
    std::array<Link,12> links;
    bool load(const uint8_t* bytes,int length,const double* spec,int count) {
        if(!bytes||!spec||length<1024||length>9000000||count!=144)return false;
        for(int i=0;i<count;i++)if(!std::isfinite(spec[i])||std::abs(spec[i])>10000000.)return false;
        for(int i=0;i<12;i++) {
            auto& link=links[i];const double* row=spec+12*i;
            int off=(int)row[0],size=(int)row[1],parent=(int)row[2];
            if(off<0||size<3||size>190000||size%3||off+12*size>length||
                parent!=(i==0?-1:(i<9?i-1:8)))return false;
            for(int j=3;j<12;j++)if(std::abs(row[j])>7.)return false;
            Frame f;f.base=P{row[3],row[4],row[5]}*1000.;
            f=rotate(f,{0.,0.,1.},row[8]);
            f=rotate(f,{0.,1.,0.},row[7]);
            f=rotate(f,{1.,0.,0.},row[6]);
            link.origin=f;link.axis=P{row[9],row[10],row[11]};link.parent=parent;
            if(((i>0&&i<8)||i>=10)&&std::abs(norm2(link.axis)-1.)>1.e-5)return false;
            // A coarse cluster can move the narrow inner pad by tenths of
            // a millimetre in a close-up. Use the same fine mesh in both views.
            if(!link.mesh.load(bytes+off,size,i>=10?.07:i==0?1.17:(i>=8?.83:1.00)))return false;
        }
        return true;
    }

    Frame finger(const Frame& tool,int index,double opening)const {
        const Link& link=links[index];
        auto f=compose(tool,link.origin);
        const double halfStroke=(81.*opening+1.6)/2.+1.;
        f.base=f.pos(link.axis*halfStroke);
        return f;
    }
    bool forward(Frames& frames,const double* q,double opening)const {
        Frame base; base.base={0.,0.,26.};
        for(int i=0;i<12;i++){
            const Link& link=links[i];
            if(i>=10){frames[i]=finger(frames[8],i,opening);continue;}
            auto f=compose(i==0 ? base:frames[link.parent],link.origin);
            if(i>0&&i<=7) {
                if(!std::isfinite(q[i-1])||std::abs(q[i-1])>7.)return false;
                f=rotate(f,link.axis,q[i-1]);
            }
            frames[i]=f;
        }
        return true;
    }
    bool fit(Frames& frames,const Origins& measured,const double* q,double opening)const {
        if(!forward(frames,q,opening))return false;
        for(int i=0;i<7;i++)if(distance(frames[i+1].base,measured[i])>.20)return false;
        return distance(frames[8].pos({120.,0.,0.}),measured[7])<.25;
    }

    // On older, positions-only snapshots, recover the local rotations solely
    // for display. Both shoulder branches must be tested because J1 and J2
    // share a vertical line. Ambiguity leaves the simple point-based view.
    bool fromPositions(Frames& frames,const Origins& points,double opening)const {
        const P upper=points[2]-points[1];
        if(std::hypot(upper.x,upper.y)<.4)return false;
        bool valid=false;
        for(int branch=0;branch<2;branch++){
            std::array<double,7> theta{};
            theta[0]=std::remainder(std::atan2(upper.x,upper.y)+branch*pi,2*pi);
            Frame parent;parent.base={0.,0.,26.};
            parent=compose(parent,links[0].origin);
            for(int i=1;i<=7;i++){
                auto f=compose(parent,links[i].origin);
                auto axis=links[i].axis;
                if(i>=2){
                    auto delta=local(f,points[i]-points[i-1]);
                    auto expected=(i==7?links[8].origin.pos({120.,0.,0.}):links[i+1].origin.base);
                    P s=expected-axis*expected.dot(axis),t=delta-axis*delta.dot(axis);
                    if(norm2(s)<.1||norm2(t)<.1)return false;
                    theta[i-1]=std::atan2(axis.dot(s.cross(t)),s.dot(t));
                }
                parent=rotate(f,axis,theta[i-1]);
            }
            Frames check;
            if(!fit(check,points,theta.data(),opening))continue;
            if(valid)return false;
            valid=true;frames=check;
        }
        return valid;
    }
};
std::shared_ptr<const CAD> installed;

bool drawCloseJaws(Scene& scene,const Frame& pad,double opening){
    const auto cad=std::atomic_load(&installed);
    if(!cad)return false;
    // Near packet columns are tool +Z, +Y, -X in the socket frame.
    // Its origin is the centre of the pad reference section, not the nose.
    const Frame tool={pad.base+pad.z*padReference,pad.z*(-1.),pad.y,pad.x};
    thread_local std::vector<Scene::Vert> projected;
    for(int id:{10,11}){
        const auto& mesh=cad->links[id].mesh;
        scene.frame=cad->finger(tool,id,opening);
        projected.resize(mesh.vertices.size());
        for(size_t i=0;i<mesh.vertices.size();++i){
            const auto& vertex=mesh.vertices[i];
            P ink=vertex.p.x>43.?P{57.,70.,86.}:P{105.,121.,139.};
            projected[i]=scene.transform(vertex,ink,3);
        }
        for(const auto& ix:mesh.faces){
            const auto& a=projected[ix[0]];
            const auto& b=projected[ix[1]];
            const auto& c=projected[ix[2]];
            if((b.q.x-a.q.x)*(c.q.y-a.q.y)>=(c.q.x-a.q.x)*(b.q.y-a.q.y))continue;
            scene.tri(a,b,c,scene.unregisteredGrip?7:3);
        }
    }
    return true;
}

bool axesOK(const Frame& f) {
    return std::abs(norm2(f.x)-1.)<.015 && std::abs(norm2(f.y)-1.)<.015 &&
           std::abs(norm2(f.z)-1.)<.015 && norm2(f.x.cross(f.y)-f.z)<.0009;
}

struct GlobalScene:Scene {
    const Origins pts;
    const double gap;
    const int status,stage;
    const Frame target;
    const bool fullCAD;
    bool hasPlug=false;
    Frame plugPose;
    Frames links;
    const CAD* geometry;
    static constexpr P silver{201.,214.,225.},white{231.,239.,247.};
    static constexpr P blue{76.,196.,249.},dark{44.,58.,76.},steel{102.,124.,148.};

    static Origins readOrigins(const double* data){
        Origins out;
        for(int i=0;i<9;i++)out[i]=P{data[3*i],data[3*i+1],data[3*i+2]};
        return out;
    }
    static int state(const double* data) {
        P x={data[30],data[31],data[32]},z={data[33],data[34],data[35]};
        if(data[36]<1.||data[36]>4.||data[36]!=std::floor(data[36])||
           norm2(x)<.2||norm2(z)<.2||norm2(x.cross(z))<.2)return 0;
        return int(data[36]);
    }
    static Frame pose(const double* data){
        return oriented({data[27],data[28],data[29]},{data[33],data[34],data[35]},{data[30],data[31],data[32]});
    }

    GlobalScene(int width,int height,uint8_t* image,double yaw,double pitch,const double* data,int n,const CAD* model,
                double zoom,double panX,double panY,bool unregistered):
        Scene(width,height,image,yaw,pitch,{0.,0.,0.},false,true),
        pts(readOrigins(data)),gap(clamp01(data[38])),status(state(data)),
        stage(data[37]>=0.&&data[37]<=4.&&data[37]==std::floor(data[37])?int(data[37]):0),
        target(pose(data)),fullCAD(model!=nullptr),geometry(model) {
        samplesPerCorner=6;
        unregisteredGrip=unregistered;
        if(n==55){
            plugPose={pts[8],{data[46],data[47],data[48]},{data[49],data[50],data[51]},{data[52],data[53],data[54]}};
            hasPlug=axesOK(plugPose);
        }
        camera(yaw,pitch);
        adjustView(zoom,panX,panY);
        const bool aligned=fullCAD&&(n>=46 ? geometry->fit(links,pts,data+39,gap) : geometry->fromPositions(links,pts,gap));
        draw(aligned);
    }

    // Fix the orbit on the taught work area. Detection, prediction, grip
    // extension and temporary target loss never drive the camera. Only a
    // measured limb leaving the normal envelope widens the field.
    void camera(double yaw,double pitch){
        double a=(std::remainder(yaw,360.)-55.)*pi/180.;
        double e=(std::clamp(pitch,-24.,47.)+31.)*pi/180.;
        view={std::sin(a)*std::cos(e),-std::cos(a)*std::cos(e),std::sin(e)};
        right={std::cos(a),std::sin(a),0.};up=view.cross(right);
        double xmin=1e6,xmax=-1e6,ymin=1e6,ymax=-1e6;
        auto include=[&](P point,double radius){
            const double x=point.dot(right),y=point.dot(up);
            xmin=std::min(x-radius,xmin);xmax=std::max(x+radius,xmax);
            ymin=std::min(y-radius,ymin);ymax=std::max(y+radius,ymax);
        };
        include({0.,0.,0.},96.);
        include({5.,-40.,320.},72.);
        include({68.,-184.,333.},74.);
        include({0.,-280.,305.},70.);
        include({-28.,-331.,24.},41.);
        include({110.,-260.,46.},52.);
        // Project the rigid pad, not the noisy cable tip, to frame where a
        // charger beneath this particular grasp would sit.
        include({pts[7].x,pts[7].y,12.},43.);
        for(int i=0;i<=7;i++)include(pts[i],i==7?76.:67.);
        include(pts[6]*.45+pts[7]*.55,90.);
        const double aScale=w/std::max(210.,(xmax-xmin)*1.12);
        const double bScale=h/std::max(190.,(ymax-ymin)*1.11);
        scale=std::min(aScale,bScale);
        cx=.5*w-scale*(xmin+xmax)*.5;
        cy=.5*h+scale*(ymin+ymax)*.5;
        light=(P{-.30,-.48,.82}+view*.24-right*.38).unit();
    }


    P project(P p) const{return {cx+scale*right.dot(p),cy-scale*up.dot(p),view.dot(p)};}
    void mix(int i,P color,double alpha) {
        alpha=clamp01(alpha);
        auto start=img+4*i;
        P old={double(start[0]),double(start[1]),double(start[2])};
        put(i,old+(color-old)*alpha);
    }
    // Narrow, depth-aware annotation. Geometry in front always occludes it.
    void line(P a,P b,P color,double width,double alpha,bool dashes=false,bool grid=false){
        a=project(a);b=project(b);
        P d=b-a;
        const bool major=std::abs(d.x)>=std::abs(d.y);
        if(!major){std::swap(a.x,a.y);std::swap(b.x,b.y);std::swap(d.x,d.y);}
        if(d.x<0.){std::swap(a,b);d=b-a;}
        if(d.x<.03)return;
        const double slope=d.y/d.x;
        const double factor=std::sqrt(1.+slope*slope);
        const double thick=std::max(.54,width*.5)*factor;
        int lo=std::max(0,int(std::ceil(a.x)));
        int hi=std::min((major?w:h)-1,int(std::floor(b.x)));
        for(int i=lo;i<=hi;i++){
            const double t=(i-a.x)/d.x;
            if(dashes&&int((i-a.x)*factor/6.)%2)continue;
            const double y=a.y+t*d.y;
            const int first=std::max(0,int(std::floor(y-thick)));
            const int last=std::min((major?h:w)-1,int(std::ceil(y+thick)));
            for(int j=first;j<=last;j++){
                const int ix=major?i:j,iy=major?j:i,id=ix+w*iy;
                if(z[id]>a.z+d.z*t+1.)continue;
                double strength=alpha*clamp01(thick+.5-std::abs(j-y));
                if(grid) {
                    double rx=double(ix)/w-.5,ry=double(iy)/h-.67;
                    strength*=clamp01(1.-2.65*(rx*rx+ry*ry));
                }
                if(strength>.005)mix(id,color,strength);
            }
        }
    }
    void orbit(P center,P x,P y,double r,P color,double weight,double alpha,bool dashed=false){
        P prior=center+x*r;
        const int n=80;
        for(int i=1;i<=n;i++){
            double angle=2.*pi*i/n;
            P next=center+(x*std::cos(angle)+y*std::sin(angle))*r;
            if(!dashed||(i/4)%2==0)line(prior,next,color,weight,alpha);
            prior=next;
        }
    }
    void softShadow(P p,double r,double strength){
        P a=project({p.x,p.y,0.});
        double width=scale*r,height=std::max(2.,width*view.z);
        int xmin=std::max(0,int(a.x-width)),xmax=std::min(w-1,int(std::ceil(a.x+width)));
        int ymin=std::max(0,int(a.y-height)),ymax=std::min(h-1,int(std::ceil(a.y+height)));
        for(int j=ymin;j<=ymax;j++){
            double row=1.-sqr((j-a.y)/height);
            for(int i=xmin;i<=xmax;i++){
                double q=row-sqr((i-a.x)/width);
                if(q>0.)mix(j*w+i,{1.,5.,11.},q*q*strength);
            }
        }
    }
    void floor() {
        P grid{111.,162.,202.};
        for(int i=-20;i<=20;i++) {
            double p=i*50.;
            const double alpha=i==0?.33:(i%2?.102:.192);
            line({p,-1000,0},{p,1000,0},grid,1.,alpha,false,true);
            line({-1000,p,0},{1000,p,0},grid,1.,alpha,false,true);
        }
        for(int i=0;i<7;i++) {
            const P projected=pts[i]-light*(pts[i].z/light.z);
            softShadow(projected,80.+.18*pts[i].z,.11);
        }
        softShadow({15.,4.,0.},115.,.48);
        softShadow({0.,0.,0.},85.,.68);
        if(status>0)softShadow(target.base,40.,.49);
    }
    void cad(int id) {
        auto& object=geometry->links[id].mesh;
        const auto f=links[id];
        static constexpr P colors[12]={
            {126,147,170},{65,85,112},{214,223,231},{185,200,217},
            {209,222,234},{158,183,204},{43,58,74},{100,125,149},
            {124,147,171},{68,86,111},{115,138,159},{115,138,159}
        };
        const P ink=colors[id];
        thread_local std::vector<Vert> projected;
        projected.resize(object.vertices.size());
        P r=local(f,right)*scale,u=local(f,up)*(-scale),v=local(f,view);
        P key=local(f,light),fill=local(f,(view*.7+P{0.,0.,.66}+right*.45).unit());
        P half=local(f,(light+view).unit()),top=local(f,{0.,0.,1.});
        P origin=project(f.base);
        for(size_t i=0;i<projected.size();i++){
            auto& src=object.vertices[i];const P p=src.p,n=src.n;
            const double fres=sqr(1.-std::abs(n.dot(v)));
            const double direct=std::max(0.,key.dot(n));
            const double partial=std::max(0.,fill.dot(n));
            const double glossy=sqr(sqr(sqr(sqr(sqr(std::max(0.,half.dot(n)))))));
            const double luma=.498+.334*direct+.168*partial+.095*n.dot(top);
            P coat=ink;
            if(id==0 && p.z<0.)coat={43.,60.,80.};
            if(id==8 && p.x>53.)coat=dark;
            if(id==9 && p.z>13.)coat={69.,88.,106.};
            if((id==10||id==11)&&p.x>43.)coat={58.,70.,85.};
            if(id==3 && p.y<10.)coat=steel;
            P color=coat*luma+P{89.,121.,152.}*(.24*fres)+P{66.,72.,75.}*glossy;
            projected[i]={{origin.x+r.dot(p),origin.y+u.dot(p),origin.z+v.dot(p)},color};
        }
        for(auto& triId:object.faces){
            const auto& a=projected[triId[0]];
            const auto& b=projected[triId[1]];
            const auto& c=projected[triId[2]];
            if((b.q.x-a.q.x)*(c.q.y-a.q.y)>=(c.q.x-a.q.x)*(b.q.y-a.q.y))continue;
            tri(a,b,c,unregisteredGrip && id>=10 ? 7:0);
        }
    }
    void cylinder(P a,P b,double r,P color,double bevel=.8,int material=0){
        double length=distance(a,b);
        if(length<.03)return;
        frame=oriented(a,b-a,{1.,0.,0.});
        box(2.*r,2.*r,r,0.,length,color,material,std::min({bevel,length*.32,r*.6}));
    }
    void fallback(Frame tool) {
        // Nine-point visualisation used only if q or the paired CAD assets
        // are unavailable. No orientation here is fed back to the arm.
        constexpr P Z{0.,0.,1.};
        cylinder({0.,0.,0.},{0.,0.,23.},75.,dark,3.);
        cylinder({0.,0.,23.},pts[0],48.,steel,3.);
        cylinder(pts[0]-Z*12.,pts[1],34.,dark,3.);
        for(int j=1;j<6;j++) {
            const auto p=pts[j],q=pts[j+1];
            const P n=normalOr(q-p,Z);
            const double radius=34.-2.*j;
            cylinder(p,q,radius,j==4?steel:silver,3.);
            P axis=normalOr((p-pts[j-1]).cross(n),perpendicular(n,{1.,0.,0.}));
            cylinder(p-axis*radius,p+axis*radius,radius+4.,dark,2.);
            for(double d:{1.,-1.})
                cylinder(p+axis*(d*radius),p+axis*(d*(radius+2.)),radius*.78,steel,1.);
        }
        cylinder(pts[5],pts[6],24.,dark,1.);
        cylinder(pts[6],tool.base,28.,steel,1.);
        cylinder(tool.base,tool.base+tool.x*63.,31.,dark,3.);
        frame=tool;
        for(double sign:{-1.,1.}) {
            double y=(gap*40.5+6.)*sign;
            frame=oriented(tool.pos({66.,y,0.}),tool.x,tool.z);
            box(22.,10.,3.,0.,76.,dark,3,1.);
        }
    }
    // Lightweight depth creases retain the joint and claw details at
    // dashboard scale. This operates on the shaded display mesh only.
    void creases(){
        constexpr int x[]={-4,4,-2,2,-2,2};
        constexpr int y[]={0,0,-3,-3,3,3};
        for(int j=5;j<h-5;j++)for(int i=5;i<w-5;i++) {
            int id=i+j*w;
            double base=z[id]; if(base<-5.e5)continue;
            double occult=0.;
            for(int k=0;k<6;k++){
                double dh=(z[id+x[k]+w*y[k]]-base)*scale;
                if(dh>2.5&&dh<50.)occult+=std::min(1.,(dh-2.5)*.18)*std::min(1.,(50.-dh)*.055);
            }
            if(occult>.01)mix(id,{2.,4.,6.},occult*.08);
        }
    }


    P targetColor()const {
        if(status==3)return {54.,223.,181.};
        if(status==2)return {94.,191.,249.};
        return {255.,179.,68.};
    }
    void offscreen() {
        if(!status)return;
        P pixel=project(target.base);
        P d={pixel.x-.5*w,pixel.y-.5*h,0.};
        const double reach=std::max(std::abs(d.x)/(.5*w-16.),std::abs(d.y)/(.5*h-16.));
        if(reach<1.)return;
        const P end=d*(1./reach)+P{.5*w,.5*h,0.};
        auto surface=[&](P point){
            return right*((point.x-cx)/scale)+up*((cy-point.y)/scale)+view*4000.;
        };
        const P forward=d.unit(),cross={forward.y,-forward.x,0.};
        for(double sign:{-1.,1.}){
            line(surface(end-forward*13.+cross*(sign*10.)),surface(end),targetColor(),4.,.92);
        }
    }
    void port() {
        P color=targetColor(), foot={target.base.x,target.base.y,0.};
        const bool estimate=status==1||status==4;
        orbit(foot,{1.,0.,0.},{0.,1.,0.},35.,color,2.2,.77,estimate);
        line(foot,target.base-target.z*41.25,color,1.35,.7,true);
        frame=target;
        auto low=ring(bodyWidth,bodyDepth,5.,-41.25);
        auto high=ring(bodyWidth,bodyDepth,5.,-.9);
        if(status==1) {
            // A coasted trajectory is a bearing, not a measured charger.
            for(const auto& shape:{low,high}){
                for(size_t j=0;j<shape.size();j++){
                    line(frame.pos(shape[j].p),frame.pos(shape[(j+1)%shape.size()].p),color,2.,.87,true);
                }
            }
            for(int i=0;i<4;i++){
                int k=i*(samplesPerCorner+1)+samplesPerCorner/2;
                line(frame.pos(low[k].p),frame.pos(high[k].p),color,1.7,.63,true);
            }
            return;
        }
        strip(low,high,estimate?P{210.,182.,128.}:P{232.,235.,238.});
        auto face=ring(insertWidth,insertDepth,4.1,0.,pi*.5);
        strip(high,face,white);
        auto lip=ring(8.34,2.56,1.28,0.);
        strip(flat(face),flat(lip),estimate?P{234.,212.,176.}:P{206.,217.,231.});
        cap(lip,{12.,18.,26.});
        for(double x:{-1.,1.})for(double y:{-1.,1.})
            cap(ring(1.5,1.5,.75,.06,0.,{x*16.5,y*(x>0?9.25:9.75),0.}),dark);
        P d=target.x*4.3;
        line(target.base-d,target.base+d,{4.,13.,23.},2.55,1.);
        for(double sign:{-1.,1.}){
            line(target.base+target.x*(22.*sign),target.base+target.x*(32.*sign),color,2.,.92);
            line(target.base+target.y*(15.*sign),target.base+target.y*(22.*sign),color,2.,.92);
        }
    }
    void cable(const Frame& connector){
        frame=connector;
        connectorBody(white);
        // The lead is a visual sketch beyond the last rigid part. Extend
        // it with a continuous tangent and let its unsupported end fade out.
        const auto p=connector.pos({0.,0.,21.15});
        const P side=connector.x*(-1.);
        P a=p+connector.z*91.;
        P b=p+side*104.+connector.z*69.;
        P c=p+side*118.;
        c.z=std::max(12.,p.z-138.);
        P before=p;
        Ring last;
        frame=Frame{};
        for(int k=0;k<=30;k++){
            const double t=k/30.,s=1.-t;
            P center=p*(s*s*s)+a*(3.*s*s*t)+b*(3.*s*t*t)+c*(t*t*t);
            const P tangent=normalOr((a-p)*(s*s)+(b-a)*(2.*s*t)+(c-b)*(t*t),connector.z);
            center.z=std::max(4.,center.z);
            P u=perpendicular(tangent,connector.y),v=tangent.cross(u);
            Ring here;here.reserve(8);
            for(int j=0;j<8;j++){
                const P radial=u*std::cos(j*pi*.25)+v*std::sin(j*pi*.25);
                here.push_back({center+radial*1.6025,radial});
            }
            const double fade=clamp01((t-.58)*2.6);
            P tone=P{237.,242.,241.}*(1.-fade*fade)+P{32.,45.,58.}*(fade*fade);
            if(k>0&&distance(before,center)>0.)strip(last,here,tone,6);
            last=std::move(here);before=center;
        }
    }
    void optics(const Frame& tool) {
        // HJ A is the recorded transform from the wrist camera into the
        // tool frame. The optical axis is distinct from the insertion axis.
        const P eye=tool.pos({77.8940873,6.0315686,56.0263359});
        const P axis=tool.rot({.85927034,-.03926213,-.51001272}).unit();
        const P x=tool.rot({.04235808,.99908709,-.00554739}).unit();
        cylinder(eye-axis*7.,eye+axis*2.,8.1,{26.,41.,55.},1.1);
        cylinder(eye+axis*2.,eye+axis*3.,5.5,blue,.22);
        const double range=axis.z<-.22 ? std::clamp(((status>0?target.base.z:0.)-eye.z)/axis.z,42.,226.):105.;
        P focus=eye+axis*range;
        if(focus.z<0.&&axis.z<-.1)focus=eye-axis*(eye.z/axis.z);
        line(eye+axis*5.,focus,blue,1.8,.88,true);
        const auto wing=normalOr(view.cross(axis),x);
        const P arrow=eye+(focus-eye)*.72;
        for(double sign:{-1.,1.})line(arrow,arrow-axis*8.+wing*(sign*5.),blue,1.9,.94);
        P ends[]={focus+x*std::min(17.,range*.114),focus-x*std::min(17.,range*.114)};
        for(auto p:ends)line(eye+axis*7.,p,blue,1.,.45);
        orbit(focus,x,axis.cross(x),4.,blue,1.,.85);
    }
    void draw(bool exact){
        floor();
        if(status>0)port();
        const P aim=normalOr(pts[7]-pts[6],{0.,0.,-1.});
        const P longAxis=status>0?target.x:P{1.,0.,0.};
        auto socket=oriented(pts[8],aim*(-1.),longAxis);
        const Frame tool=exact ? links[8] :
                Frame{pts[6]+aim*47.64,aim,socket.y,socket.x};
        if(exact){
            for(int id=0;id<(unregisteredGrip?10:12);id++)cad(id);
        } else fallback(tool);
        if(stage==1||stage==4){
            Frame plug=oriented(pts[8],tool.x*(-1.),tool.z);
            if(hasPlug)plug=plugPose;
            cable(plug);
        } else if((stage==2||stage==3)&&status>=2) {
            Frame seated=target;seated.base=target.base-target.z*5.5;cable(seated);
        }
        if(exact && unregisteredGrip){cad(10);cad(11);}
        optics(tool);
        creases();
        offscreen();
    }
};
}
extern "C" int install_workcell_meshes(const unsigned char* bytes,int length,const double* spec,int count) noexcept {
    try {
        if(std::atomic_load(&installed))return 1;
        auto cad=std::make_shared<CAD>();
        if(!cad->load(bytes,length,spec,count))return 0;
        std::atomic_store(&installed,std::shared_ptr<const CAD>(cad));
        return 1;
    }catch(...){return 0;}
}

extern "C" int render_workcell_registered(uint8_t* out,int width,int height,const double* params,int count,
                                    double yaw,double pitch,double zoom,double panX,double panY,
                                    int unregistered) noexcept {
    const bool global=count==39||count==46||count==55;
    if(!out||!params||width<40||height<40||width>2200||height>1800||(!global&&count!=14&&count!=27&&count!=35))return 0;
    const double maxValue=global?2200.:350.;
    for(int j=0;j<count;j++)if(!std::isfinite(params[j])||std::abs(params[j])>maxValue)return 0;
    if(!std::isfinite(yaw)||!std::isfinite(pitch))return 0;
    if(!std::isfinite(zoom)||!std::isfinite(panX)||!std::isfinite(panY)||
            zoom<.25||zoom>8.||std::abs(panX)>5.||std::abs(panY)>5.)return 0;
    auto v=[&](int i){return P{params[i],params[i+1],params[i+2]};};
    try {
        if(global) {
            auto model=std::atomic_load(&installed);
            GlobalScene s(width,height,out,yaw,pitch,params,count,model.get(),zoom,panX,panY,unregistered!=0);
            return 1;
        }
        Frame f={v(0),v(3),v(6),v(9)};
        if(!axesOK(f))return 0;
        Frame jaw;
        if(count==27||count==35){
            jaw={v(14),v(17),v(20),v(23)};
            if(!axesOK(jaw)||params[26]<0.||params[26]>1.)return 0;
        }
        Scene s(width,height,out,yaw,pitch,f.base,params[13]>.5);
        s.unregisteredGrip=unregistered!=0;
        s.adjustView(zoom,panX,panY);
        s.draw(f,std::clamp(params[12],9.,22.),count>=27?&jaw:nullptr,count>=27?params[26]:0.,count==35?params+27:nullptr);
        return 1;
    } catch(...){return 0;}
}

extern "C" int render_workcell_view(uint8_t* out,int width,int height,const double* params,int count,
                                    double yaw,double pitch,double zoom,double panX,double panY) noexcept {
    return render_workcell_registered(out,width,height,params,count,yaw,pitch,zoom,panX,panY,0);
}
extern "C" int render_workcell(uint8_t* out,int width,int height,const double* params,int count,double yaw,double pitch) noexcept {
    return render_workcell_view(out,width,height,params,count,yaw,pitch,1.,0.,0.);
}

// A position interpolated in world space is not generally on the path
// implied by the interpolated joint angles. Reconstruct display-only origins
// from those angles and carry the cable tip in the local tool frame.
// Raw observation packets still pass through the strict fit test above.
extern "C" int workcell_inbetween(double* v,const double* a,const double* b,
                                  int count,double u) noexcept {
    if(!v||!a||!b||(count!=46&&count!=55)||!(u>=0.&&u<=1.))return 0;
    auto cad=std::atomic_load(&installed);
    if(!cad)return 0;
    Frames f0,f1,f;
    auto p0=GlobalScene::readOrigins(a),p1=GlobalScene::readOrigins(b);
    if(!cad->fit(f0,p0,a+39,a[38])||!cad->fit(f1,p1,b+39,b[38])||
       !cad->forward(f,v+39,v[38]))return 0;
    auto write=[v](int i,P p){v[i]=p.x;v[i+1]=p.y;v[i+2]=p.z;};
    for(int i=0;i<7;i++)write(3*i,f[i+1].base);
    write(21,f[8].pos({120.,0.,0.}));
    P t0=local(f0[8],p0[8]-f0[8].base),t1=local(f1[8],p1[8]-f1[8].base);
    write(24,f[8].pos(t0*(1.-u)+t1*u));
    return 1;
}
