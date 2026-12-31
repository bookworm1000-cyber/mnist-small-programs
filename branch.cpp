#include <cmath>
#include <cstdio>
#include <random>
#include <algorithm>
#include <vector>
#include <unordered_set>
#include <immintrin.h>
using namespace std;
using ull=unsigned long long;
struct node {
 float f;
 int p,r;
 ull hash,mask;
 int items[16];
};
extern "C" __declspec(dllexport) int branch(int width,int n,int maxdepth,int save,int seed,const float *cost,const float* pair,const int *id,int *out,float noise){
 std::mt19937 gen(seed);
 vector<ull> key(n);
 for(auto &v:key)v=(ull(gen())<<32)|gen();
 vector<node>a(width),b(width);
 vector<float>local(n*width),local2(n*width);
 node start={};start.f=0;a[0]=start;
 copy_n(cost,n,&local[0]);
 int count=0,used=1;
 vector<node> shortlist;
 vector<float> jitter(8192);
 for(float& x:jitter)x=std::normal_distribution<float>(0,noise)(gen);
 for(int depth=1;depth<=maxdepth;depth++){
  shortlist.clear();
  float mx=1e20f;
  for(int i=0;i<used;i++){
   const float *p=&local[i*n];
   ull mask=a[i].mask;
   float *jt=&jitter[gen()%(8192-n)];
   for(int j=0;j<n;j++){
    float pen=jt[j]+a[i].f+p[j];
    if(pen>=mx || (mask&(1ULL<<id[j]))) continue;
    node nd;
    nd.f=pen;nd.p=i;nd.r=j;
    nd.hash=a[i].hash^key[j];nd.mask=mask|(1ULL<<id[j]);
    shortlist.emplace_back(nd);
    if(shortlist.size()>=width*12){
     nth_element(shortlist.begin(),shortlist.begin()+width*6,shortlist.end(),[](const node&l,const node&r){return l.f<r.f;});
     mx=shortlist[width*6].f;
     shortlist.resize(width*6);
    }
   }
  }
  sort(shortlist.begin(),shortlist.end(),[](const node& l,const node& r){return l.f<r.f;});
  unordered_set<ull> seen;
  int cnt=0;
  for(auto& nd:shortlist){
   if(!seen.insert(nd.hash).second)continue;
   int i=nd.p,r=nd.r;
   node& cur=b[cnt];
   cur=nd;
   cur.f=a[i].f+local[i*n+r];
   copy_n(a[i].items,depth-1,cur.items);
   cur.items[depth-1]=r;
   float *dst=&local2[cnt*n],*src=&local[i*n];
   auto t=&pair[r*n];
   if(depth<maxdepth)for(int j=0;j<n;j++)dst[j]=src[j]+t[j];
   if(cnt<save) {
    copy_n(cur.items,depth,out+maxdepth*count);
    count++;
   }
   if(++cnt==width)break;
  }
  swap(a,b);swap(local,local2);
  used=cnt;
 }
 return count;
}
