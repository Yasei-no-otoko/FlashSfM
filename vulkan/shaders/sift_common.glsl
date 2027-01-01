// Port of FlashSfM SIFT (csrc/sift.cu, Apache-2.0).
layout(set=0,binding=0,std430) readonly buffer Input { uint src[]; };
layout(set=0,binding=1,std430) buffer Gaussians { float G[]; };
layout(set=0,binding=2,std430) readonly buffer Sizes { ivec2 sizes[]; };
layout(set=0,binding=3,std430) buffer Candidates { vec4 cand[]; };
layout(set=0,binding=4,std430) buffer CandidateCount { int ncand[]; };
layout(set=0,binding=5,std430) buffer Histogram { int hist[]; };
layout(set=0,binding=6,std430) buffer Selected { vec4 sel[]; };
layout(set=0,binding=7,std430) buffer SelectedCount { int nsel[]; };
layout(set=0,binding=8,std430) buffer Keypoints { vec4 okp[]; };
layout(set=0,binding=9,std430) buffer Descriptors { uint odesc[]; };
layout(set=0,binding=10,std430) buffer OutputCount { int ocnt[]; };
layout(set=0,binding=11,std430) readonly buffer Constants { uint cfg[]; };
layout(push_constant) uniform PC {int B,W,H,K,M,npix,o,ow,oh,prevw,g_off,prev_off;float peak,edge;int maxOri,pad;} pc;
#define NS 6
#define BINS 1024
#define T 32
#define R 15
#define A (T+2*R)
int byteAt(int i){return int((src[i>>2]>>uint((i&3)*8))&255u);}
float weight(int f,int s,int k){return uintBitsToFloat(cfg[(f*NS+s)*(R+1)+k]);}
int rad(int f,int s){return int(cfg[2*NS*(R+1)+f*NS+s]);}
int octw(int o){return int(cfg[2*NS*(R+1)+2*NS+3*o]);}
int octh(int o){return int(cfg[2*NS*(R+1)+2*NS+3*o+1]);}
int octoff(int o){return int(cfg[2*NS*(R+1)+2*NS+3*o+2]);}
