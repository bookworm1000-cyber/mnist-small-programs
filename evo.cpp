#include <cmath>
#include <cstdio>
#include <random>
#include <algorithm>
#include <vector>
#include <unordered_set>
#include <immintrin.h>
using namespace std;
using v=__m256;
inline v bc(float x){return _mm256_set1_ps(x);}
inline float sum8(v a){float tmp[8];_mm256_storeu_ps(tmp,a);float s=0;for(float f:tmp)s+=f;return s;}
extern "C" __declspec(dllexport) void evolve(int d,int m,int n,int steps,int seed,int pop,int *s,const float *c,const float* x,const int* y,const float* weight,float margin,float cap,float bias,float heat,float share) {
 std::mt19937 gen(seed);
 auto rr=[&](){return gen()*(1./4294967296.);};
 int l=n/8;
 auto alloc=[&](size_t n){return (v*)_aligned_malloc(32*n,32);};
 auto X=alloc(d*l),Y=alloc(10*l),z=alloc((pop+1)*10*l),mask=alloc(l);
 float mean[64]={};
 for(int r=0;r<d;r++) {
  float t=0;
  for(int i=0;i<l;i++){X[r*l+i]=_mm256_loadu_ps(x+r*n+8*i);t+=sum8(X[r*l+i]);}
  mean[r]=t/n;
 }
 for(int i=0;i<l;i++)mask[i]=_mm256_loadu_ps(weight+8*i);
 for(int k=0;k<10;k++)for(int i=0;i<l;i++)Y[k*l+i]=_mm256_castsi256_ps(_mm256_cmpeq_epi32(_mm256_loadu_si256((const __m256i*)(y+8*i)),_mm256_set1_epi32(k)));
 auto loss=[&](v* a){
  v accum=bc(0);
  for(int i=0;i<l;i++){
   v mx=bc(-1e6),truth=bc(0);
   #define K(KK) {int t=KK*l+i;v p=a[t],yk=Y[t];truth=_mm256_or_ps(truth,_mm256_and_ps(p,yk));mx=_mm256_max_ps(mx,_mm256_blendv_ps(p,bc(-1e6),yk));}
   K(0) K(1) K(2) K(3) K(4) K(5) K(6) K(7) K(8) K(9)
   #undef K
   v f=_mm256_max_ps(bc(0),_mm256_add_ps(bc(margin),_mm256_sub_ps(mx,truth)));
   v h=_mm256_min_ps(bc(cap),f);
   accum=_mm256_fmadd_ps(mask[i],_mm256_mul_ps(h,h),accum);
  }
  return sum8(accum)/(margin*margin*n);
 };
 vector<float> fit(pop);
 vector<int> order(pop);
 auto scores=[&](int a){return z+(a*10)*l;};
 for(int a=0;a<pop;a++){
  order[a]=a;
  for(int k=0;k<10;k++)for(int i=0;i<l;i++){
    v t=bc(0);
    for(int r=0;r<d;r++)t=_mm256_fmadd_ps(bc(c[s[a*d+r]*10+k]),X[r*l+i],t);
    scores(a)[k*l+i]=t;
  }
  fit[a]=loss(scores(a));
 }
 auto cmp=[&](int a,int b){return fit[a]<fit[b];};
 sort(order.begin(),order.end(),cmp);
 unordered_set<unsigned long long> seen;
 int q[64],mut[64],map[64];
 auto scratch=scores(pop);
 for(int t=0;t<steps;t++){
  int ia=int(pop*rr()*rr()*rr()),ib=gen()%pop;
  int a=order[ia],b=order[ib];
  int *pa=s+d*a,*pb=s+d*b;
  double f=rr()<share?.055+.49*rr():0;
  int u=0;
  for(int j=0;j<d;j++)q[j]=(f>0 && pa[j]!=pb[j] && rr()<f)?pb[j]:pa[j];
  int nmut=rr()<.55?1:int(1+4*rr()*rr());
  if(f>0 && rr()<.42)nmut=0;
  for(int j=0;j<nmut;j++)q[gen()%d]=gen()%m;
  unsigned long long h=0;
  for(int j=0;j<d;j++){
   h=h*113+q[j];
   if(pa[j]!=q[j])mut[u++]=j;
  }
  if(!u || !seen.insert(h).second)continue;
  if(bias>0){
   float r=0;
   for(int k=0;k<10;k++){
    float t=0;
    for(int j=0;j<u;j++){int e=mut[j];t+=mean[e]*(c[q[e]*10+k]-c[pa[e]*10+k]);}
    r+=t*t;
   }
   if(r>bias)continue;
  }
  for(int k=0;k<10;k++){
   int j=mut[0];v delta=bc(c[q[j]*10+k]-c[pa[j]*10+k]);
   v *src=scores(a)+k*l,*dst=scratch+k*l;
   for(int i=0;i<l;i++)dst[i]=_mm256_fmadd_ps(delta,X[j*l+i],src[i]);
   for(int r=1;r<u;r++){
    int g=mut[r];v add=bc(c[q[g]*10+k]-c[pa[g]*10+k]);
    for(int i=0;i<l;i++)dst[i]=_mm256_fmadd_ps(add,X[g*l+i],dst[i]);
   }
  }
  float cost=loss(scratch);
  int last=order.back();
  if(cost>fit[last]+heat*(1.-double(t)/steps))continue;
  int limit=int(1.+rr()*3.);
  int extra=last,nearest=1000;
  for(int i=0;i<pop;i++){
   int r=order[i];int dist=0;
   for(int j=0;j<d;j++)dist+=q[j]!=s[d*r+j];
   if(dist<nearest){extra=r;nearest=dist;}
  }
  if(nearest==0)continue;
  if(nearest<=limit && rr()<.80){if(cost>=fit[extra])continue;last=extra;}
  memcpy(s+last*d,q,d*sizeof(int));
  memcpy(scores(last),scratch,10*l*sizeof(v));
  fit[last]=cost;
  sort(order.begin(),order.end(),cmp);
 }
 vector<int> out;
 for(int a:order)out.insert(out.end(),s+a*d,s+(a+1)*d);
 copy(out.begin(),out.end(),s);
 for(auto p:{X,Y,z,mask})_aligned_free(p);
}
