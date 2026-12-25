// Explicit periodic reaction/diffusion and particle-field exchange.
#include "viva_module.h"
#include <vector>
#include <map>
#include <string>
#include <fstream>
#include <cmath>
#include <stdexcept>
#include <algorithm>
#include <numeric>
#include <cstring>
#include <cstdio>
#include <memory>
struct E{
 std::string role;int g=0,n=0;size_t M=0;double L=0,dt=0,k1=0,k2=0,D[3]{},maxdt=0,gain[2]{},total=0;
 uint64_t tick=0;int64_t itick=0,count=0;double conversion=0,mass_error=0;
 std::map<std::string,uint64_t> epochs;
 std::vector<double>field,out,pos,force,cosx,sinx;
 std::vector<int64_t>occ,types;
};
static void err(char*e,size_t n,const char*s){if(n)std::snprintf(e,n,"%s",s);}
static void* create(const char*cfg,char*msg,size_t cap){try{
 auto e=std::make_unique<E>();std::ifstream f(cfg);
 f>>e->role>>e->g>>e->n>>e->L>>e->dt>>e->k1>>e->k2>>e->D[0]>>e->D[1]>>e->D[2]>>e->maxdt>>e->gain[0]>>e->gain[1]>>e->total;
 if(!f||(e->role!="reaction"&&e->role!="diffusion"&&e->role!="sense")||e->g<2||e->n<1||e->L<=0||e->dt<=0||e->maxdt<=0||e->total<=0||e->k1<0||e->k2<0||*std::min_element(e->D,e->D+3)<0)
  throw std::runtime_error("invalid spatial manifest");
 e->M=size_t(e->g)*e->g;e->cosx.resize(e->g);e->sinx.resize(e->g);
 for(int j=0;j<e->g;++j){double x=2*std::acos(-1.)*(j+.5)/e->g;e->cosx[j]=std::cos(x);e->sinx[j]=std::sin(x);}
 return e.release();}catch(const std::exception&e){err(msg,cap,e.what());return nullptr;}}
static void shape(const viva_view&v,uint32_t dtype,std::initializer_list<uint64_t> dims){
 if(v.dtype!=dtype||v.rank!=dims.size()||!v.data)throw std::runtime_error("spatial face mismatch");size_t i=0,n=1;for(auto d:dims){if(v.shape[i++]!=d)throw std::runtime_error("spatial shape mismatch");n*=d;}if(v.bytes!=n*8)throw std::runtime_error("spatial length mismatch");}
template<class T>void copy(const viva_view&v,std::vector<T>&out){auto*p=static_cast<const T*>(v.data);out.assign(p,p+v.bytes/sizeof(T));}
static int bind(void*o,const char*port,const viva_view*v,char*msg,size_t cap){try{
 auto&e=*static_cast<E*>(o);std::string p=port;uint64_t g=e.g,n=e.n;
 if((e.role=="reaction"&&p=="fields")||(e.role=="diffusion"&&p=="reacted")||(e.role=="sense"&&p=="fields")){
  shape(*v,VIVA_F64,{3,g,g});copy(*v,e.field);
 }else if(e.role=="reaction"&&p=="occupancy"){shape(*v,VIVA_I64,{2,g,g});copy(*v,e.occ);}
 else if(e.role=="sense"&&p=="positions"){shape(*v,VIVA_F64,{n,2});copy(*v,e.pos);}
 else if(e.role=="sense"&&p=="types"){shape(*v,VIVA_I64,{n});copy(*v,e.types);}
 else if((e.role=="diffusion"&&p=="reaction_tick")||(e.role=="sense"&&(p=="md_tick"||p=="diff_tick"))){
  shape(*v,VIVA_I64,{});if(*static_cast<const int64_t*>(v->data)!=int64_t(v->generation))throw std::runtime_error("clock value mismatch");}
 else throw std::runtime_error("invalid spatial port");
 e.epochs[p]=v->generation;return 0;}catch(const std::exception&e){err(msg,cap,e.what());return 1;}}
static void expect(E&e,std::initializer_list<const char*>ports,uint64_t at){for(auto p:ports)if(!e.epochs.count(p)||e.epochs.at(p)!=at)throw std::runtime_error(std::string("missing/stale ")+p);}
static void check_field(const E&e,const std::vector<double>&x){double total=0;for(double v:x){if(!std::isfinite(v)||v< -1e-9)throw std::runtime_error("negative/nonfinite field");total+=v;}if(std::abs(total-e.total)>1e-9*e.total)throw std::runtime_error("mass ledger mismatch");}
static void reaction(E&e,double dt){auto M=e.M;e.out.resize(3*M);double f=2.0*M/e.n;
 if(std::accumulate(e.occ.begin(),e.occ.end(),int64_t(0))!=e.n||*std::min_element(e.occ.begin(),e.occ.end())<0)throw std::runtime_error("catalyst ledger");
 for(size_t i=0;i<M;++i){double a=e.field[i],b=e.field[M+i],c=e.field[2*M+i],u=e.k1*f*e.occ[i],v=e.k2*f*e.occ[M+i];
  double ea=std::exp(-u*dt),eb=std::exp(-v*dt);
  double add=std::abs(v-u)<1e-10?u*dt*ea:u*(ea-eb)/(v-u);
  double aa=a*ea,bb=b*eb+a*add;
  e.out[i]=aa;e.out[M+i]=bb;e.out[2*M+i]=a+b+c-aa-bb;
 }}
static void diffusion(E&e,double dt){int g=e.g;size_t M=e.M;double dx=e.L/g,dx2=dx*dx,dmax=*std::max_element(e.D,e.D+3);
 double h=std::min(e.maxdt,dmax>0?dx2/(4*dmax):e.maxdt);int steps=std::max(1,int(std::ceil(dt/h)));double sub=dt/steps;
 e.out=e.field;std::vector<double>next(3*M);
 for(int s=0;s<steps;++s){for(int z=0;z<3;++z){double alpha=e.D[z]*sub/dx2;size_t b=z*M;
  for(int y=0;y<g;++y){int ym=(y+g-1)%g,yp=(y+1)%g;for(int x=0;x<g;++x){
   int xm=(x+g-1)%g,xp=(x+1)%g;size_t i=b+y*g+x;double c=e.out[i];
   next[i]=c+alpha*(e.out[b+y*g+xp]+e.out[b+y*g+xm]+e.out[b+yp*g+x]+e.out[b+ym*g+x]-4*c);
  }}}e.out.swap(next);}
}
static void sense(E&e){auto M=e.M;int g=e.g;e.occ.assign(2*M,0);e.force.assign(8,0.);e.count=e.n;
 for(int i=0;i<e.n;++i){int t=int(e.types[i]);if(t!=1&&t!=2)throw std::runtime_error("unknown catalyst type");
  double x=e.pos[2*i],y=e.pos[2*i+1];if(!(x>=0&&x<e.L&&y>=0&&y<e.L))throw std::runtime_error("position outside periodic box");
  int ix=std::min(g-1,int(x*g/e.L)),iy=std::min(g-1,int(y*g/e.L));e.occ[(t-1)*M+iy*g+ix]++;}
 for(int j=0;j<2;++j){double a=0,b=0,c=0,d=0;for(int y=0;y<g;++y)for(int x=0;x<g;++x){double v=e.field[j*M+y*g+x];a+=v*e.cosx[x];b+=v*e.sinx[x];c+=v*e.cosx[y];d+=v*e.sinx[y];}
  double f=2*e.gain[j]/M;e.force[4*j]=f*b;e.force[4*j+1]=-f*a;e.force[4*j+2]=f*d;e.force[4*j+3]=-f*c;}
 double total=std::accumulate(e.field.begin(),e.field.end(),0.);e.mass_error=std::abs(total-e.total);
 e.conversion=std::accumulate(e.field.begin()+2*M,e.field.end(),0.)/e.total;}
static int advance(void*o,uint64_t begin,uint64_t end,char*msg,size_t cap){try{
 auto&e=*static_cast<E*>(o);if(begin!=e.tick||end<=begin||end>INT64_MAX)throw std::runtime_error("noncontiguous spatial advance");
 check_field(e,e.field);double h=(end-begin)*e.dt;
 if(e.role=="reaction"){expect(e,{"fields","occupancy"},begin);reaction(e,h);check_field(e,e.out);}
 else if(e.role=="diffusion"){expect(e,{"reacted","reaction_tick"},end);diffusion(e,h);check_field(e,e.out);}
 else {expect(e,{"fields","positions","types","md_tick","diff_tick"},end);sense(e);}
 e.epochs.clear();e.tick=end;e.itick=end;return 0;}catch(const std::exception&e){err(msg,cap,e.what());return 1;}}
static void expose(viva_view*v,uint32_t dtype,const void*ptr,std::initializer_list<uint64_t> dims){v->dtype=dtype;v->rank=dims.size();v->data=ptr;v->bytes=8;size_t i=0;for(auto d:dims){v->shape[i++]=d;v->bytes*=d;}}
static int read(void*o,const char*port,viva_view*v,char*msg,size_t cap){try{auto&e=*static_cast<E*>(o);std::string p=port;*v={};v->generation=e.tick;uint64_t g=e.g;
 if(p=="tick")expose(v,VIVA_I64,&e.itick,{});
 else if((e.role=="reaction"&&p=="reacted")||(e.role=="diffusion"&&p=="fields"))expose(v,VIVA_F64,e.out.data(),{3,g,g});
 else if(e.role=="sense"&&p=="occupancy")expose(v,VIVA_I64,e.occ.data(),{2,g,g});
 else if(e.role=="sense"&&p=="control")expose(v,VIVA_F64,e.force.data(),{8});
 else if(e.role=="sense"&&p=="conversion")expose(v,VIVA_F64,&e.conversion,{});
 else if(e.role=="sense"&&p=="mass_error")expose(v,VIVA_F64,&e.mass_error,{});
 else if(e.role=="sense"&&p=="particle_count")expose(v,VIVA_I64,&e.count,{});
 else throw std::runtime_error("unknown spatial output");return 0;}catch(const std::exception&e){err(msg,cap,e.what());return 1;}}
static void close_(void*o){delete static_cast<E*>(o);}
static const viva_module_v1 api={1,sizeof(viva_module_v1),"spatio-flux.native.explicit",create,advance,read,bind,close_};
extern "C" const viva_module_v1*viva_get_module_v1(){return &api;}
