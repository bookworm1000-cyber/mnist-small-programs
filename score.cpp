#include <cmath>
#include <algorithm>
#include <immintrin.h>
#include <vector>
using namespace std;
using v=__m256;
inline v bc(float x){return _mm256_set1_ps(x);}
inline float sum8(v x){float a[8];_mm256_storeu_ps(a,x);float s=0;for(float z:a)s+=z;return s;}
// Evaluate thousands of simultaneous edits relative to a base model,
// using three vectorized accumulators: 0-1 accuracy, clipped near-margin
// reliability and an extra vote for the held-out training partition.
extern "C" __declspec(dllexport) void score(int n,int q,const int *s,const int *mut,const float *X,const float *c,const int *y,const float *vw,float *res,float margin,float blend,float weight){
  int l=n/8;
  auto alloc=[](size_t m){return (v*)_aligned_malloc(32*m,32);};
  v *z=alloc(10*l),*w=alloc(l),*mask=alloc(10*l),*x=alloc(47*l);
  for(int i=0;i<l;i++){
    for(int j=0;j<47;j++)x[j*l+i]=_mm256_loadu_ps(X+j*n+i*8);
    w[i]=_mm256_loadu_ps(vw+8*i);
    for(int k=0;k<10;k++){
      v a=bc(0);
      for(int j=0;j<47;j++)a=_mm256_fmadd_ps(x[j*l+i],bc(c[10*s[j]+k]),a);
      z[k*l+i]=a;
      mask[k*l+i]=_mm256_castsi256_ps(_mm256_cmpeq_epi32(_mm256_loadu_si256((const __m256i*)(y+8*i)),_mm256_set1_epi32(k)));
    }
  }
  for(int j=0;j<q;j++){
    int a=mut[j*6+0],b=mut[j*6+1],d=mut[j*6+2],r=mut[j*6+3],t=mut[j*6+4],u=mut[j*6+5];
    float da[10],db[10],dd[10];
    for(int k=0;k<10;k++){da[k]=c[10*r+k]-c[10*s[a]+k];db[k]=c[10*t+k]-c[10*s[b]+k];dd[k]=c[10*u+k]-c[10*s[d]+k];}
    v accum=bc(0);
    for(int i=0;i<l;i++){
      v h=x[a*l+i],g=x[b*l+i],m=x[d*l+i],mx=bc(-100),truth=bc(0);
      #define K(KK) {int o=KK*l+i;v p=_mm256_fmadd_ps(h,bc(da[KK]),_mm256_fmadd_ps(g,bc(db[KK]),_mm256_fmadd_ps(m,bc(dd[KK]),z[o])));v yk=mask[o];truth=_mm256_blendv_ps(truth,p,yk);mx=_mm256_blendv_ps(_mm256_max_ps(mx,p),mx,yk);}
      K(0) K(1) K(2) K(3) K(4) K(5) K(6) K(7) K(8) K(9)
      #undef K
      v a0=_mm256_sub_ps(truth,mx);
      v soft=_mm256_div_ps(a0,_mm256_add_ps(_mm256_andnot_ps(bc(-0.f),a0),bc(margin)));
      v hard=_mm256_and_ps(_mm256_cmp_ps(a0,bc(0),_CMP_GT_OQ),bc(1.f));
      v near0=_mm256_max_ps(bc(-1),_mm256_min_ps(bc(1),_mm256_mul_ps(bc(0.5f/margin),a0)));
      v total=_mm256_fmadd_ps(bc(blend),soft,_mm256_fmadd_ps(bc(weight),near0,hard));
      accum=_mm256_fmadd_ps(w[i],total,accum);
    }
    res[j]=sum8(accum);
  }
  for(auto p:{z,w,mask,x})_aligned_free(p);
}
