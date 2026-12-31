// Windows adapter: _setmode makes stdin binary before handing control to the
// unmodified program. No changes to parsing, classification or outputs.
#include <io.h>
#include <fcntl.h>
#define main lm_main
#include "lm/lambda-m.c"
#undef main
int main(int argc,char **argv){
  if(_setmode(_fileno(stdin),_O_BINARY)==-1)return 1;
  return lm_main(argc,argv);
}
