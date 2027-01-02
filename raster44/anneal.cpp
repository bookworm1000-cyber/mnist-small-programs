#include <cmath>
#include <cstring>
#include <random>
#include <algorithm>
#include <vector>
extern "C" __declspec(dllexport) void draw(int n, int batch, int rounds, unsigned seed, const float* w, const float* g, const float* h, float t0, float* dest){
 std::mt19937 rng(seed);
 std::uniform_real_distribution<float> uni;
 std::vector<int> perm(n);
 for(int i=0;i<n;i++)perm[i]=i;
 std::vector<float> a(n);
 for(int iter=0;iter<batch;iter++){
  float* z=dest+iter*n;
  std::copy(w,w+n,z);std::copy(g,g+n,a.begin());
  float temp=t0*(0.35f+uni(rng)*2.5f);
  for(int cycle=0;cycle<rounds;cycle++){
   std::shuffle(perm.begin(),perm.end(),rng);
   for(int id:perm){
    const float* row=h+id*n;
    float step=1-2*z[id], diff=step*a[id]+.5f*row[id];
    if(diff<=0 || (cycle+2<rounds && diff<temp*12 && uni(rng)<expf(-diff/temp))){
     z[id]+=step;
     for(int j=0;j<n;j++)a[j]+=step*row[j];
    }
   }
   temp*=.815f;
  }
 }
}
