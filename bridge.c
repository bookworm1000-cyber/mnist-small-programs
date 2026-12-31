// Extract features from upstream λM without modifying its source, for training only.
#define main lm_main
#include "lm/lambda-m.c"
#undef main
__declspec(dllexport) void extract(unsigned char *x,float *f,int n){
    for(int i=0;i<n;i++)features(x+784*i,f+47*i);
}
