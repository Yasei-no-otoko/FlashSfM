// Derived from FlashSfM csrc/match.cu; Apache-2.0.
#include <vulkan/vulkan.h>
#include <chrono>
#include <cmath>
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>
#define API extern "C" __declspec(dllexport)
static void ck(VkResult v,const char* op){if(v!=VK_SUCCESS)throw std::runtime_error(std::string(op)+": "+std::to_string(v));}
struct Ctx{
 VkInstance ins{};VkPhysicalDevice phy{};VkDevice dev{};VkQueue q{};uint32_t family=0;
 VkPhysicalDeviceProperties props{};VkPhysicalDeviceMemoryProperties mem{};
 VkDescriptorSetLayout dsl{}; VkPipelineLayout pl{};VkPipeline pipe{},compact_pipe{};VkDescriptorPool pool{};VkDescriptorSet ds{};VkCommandPool cp{};VkCommandBuffer cb{};VkFence fence{};VkQueryPool qp{};bool timing=false;bool cooperative=false;bool byte_storage=false;bool float_atomics=false;
 struct Buf{VkBuffer b{};VkDeviceMemory m{};void* p{};VkDeviceSize n{};};
 Buf bufs[14]{};
 void freebuf(Buf &b){if(b.p)vkUnmapMemory(dev,b.m);if(b.b)vkDestroyBuffer(dev,b.b,nullptr);if(b.m)vkFreeMemory(dev,b.m,nullptr);b={};}
 void alloc(Buf& b,VkDeviceSize n,bool cached=false){
  if(b.n>=n)return;freebuf(b);b.n=n;
  VkBufferCreateInfo ci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};ci.size=n;ci.usage=VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;ci.sharingMode=VK_SHARING_MODE_EXCLUSIVE;
  ck(vkCreateBuffer(dev,&ci,nullptr,&b.b),"buffer");VkMemoryRequirements req;vkGetBufferMemoryRequirements(dev,b.b,&req);
  uint32_t idx=UINT32_MAX;int score=-1;
  for(uint32_t i=0;i<mem.memoryTypeCount;i++){auto f=mem.memoryTypes[i].propertyFlags; if((req.memoryTypeBits&(1u<<i))&&(f&(VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT|VK_MEMORY_PROPERTY_HOST_COHERENT_BIT))==(VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT|VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)){
   int s=((f&VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)?2:0)+((f&VK_MEMORY_PROPERTY_HOST_CACHED_BIT)?(cached?8:1):0);if(s>score){score=s;idx=i;}
  }}
  if(idx==UINT32_MAX)throw std::runtime_error("no coherent mapped buffer memory");
  VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};ai.allocationSize=req.size;ai.memoryTypeIndex=idx;
  ck(vkAllocateMemory(dev,&ai,nullptr,&b.m),"alloc");ck(vkBindBufferMemory(dev,b.b,b.m,0),"bind");ck(vkMapMemory(dev,b.m,0,VK_WHOLE_SIZE,0,&b.p),"map");
 }
 Ctx(const char* spv,uint32_t slots=4,uint32_t pcsize=16,const char* compact_spv=nullptr){
  cooperative=std::string(spv).find("batch_match_coop")!=std::string::npos;
  if(compact_spv&&!cooperative)throw std::runtime_error("compact matcher requires wave32 cooperative path");
  float_atomics=std::string(spv).find("igs_raster_ref.spv")!=std::string::npos||std::string(spv).find("gp_direct.spv")!=std::string::npos;
  byte_storage=cooperative||std::string(spv).find("dense.spv")!=std::string::npos||std::string(spv).find("igs_loss_moments.spv")!=std::string::npos;
  VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};app.apiVersion=VK_API_VERSION_1_3;VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};ici.pApplicationInfo=&app;ck(vkCreateInstance(&ici,nullptr,&ins),"instance");
  uint32_t n=0;ck(vkEnumeratePhysicalDevices(ins,&n,nullptr),"enumerate");std::vector<VkPhysicalDevice> devs(n);ck(vkEnumeratePhysicalDevices(ins,&n,devs.data()),"enumerate");
  for(auto d:devs){VkPhysicalDeviceProperties p;vkGetPhysicalDeviceProperties(d,&p);if(p.vendorID==0x1002){phy=d;props=p;break;}}if(!phy)throw std::runtime_error("AMD Vulkan device not found");
  if(compact_spv){
   VkPhysicalDeviceSubgroupProperties sgp{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES};VkPhysicalDeviceVulkan13Properties p13{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_PROPERTIES};sgp.pNext=&p13;
   VkPhysicalDeviceProperties2 p2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};p2.pNext=&sgp;vkGetPhysicalDeviceProperties2(phy,&p2);
   if(!(sgp.supportedStages&VK_SHADER_STAGE_COMPUTE_BIT)||!(sgp.supportedOperations&VK_SUBGROUP_FEATURE_ARITHMETIC_BIT)||p13.minSubgroupSize>32||p13.maxSubgroupSize<32)throw std::runtime_error("compact matcher requires Wave32 subgroup arithmetic");
  }
  vkGetPhysicalDeviceMemoryProperties(phy,&mem);vkGetPhysicalDeviceQueueFamilyProperties(phy,&n,nullptr);std::vector<VkQueueFamilyProperties> qs(n);vkGetPhysicalDeviceQueueFamilyProperties(phy,&n,qs.data());
  uint32_t i=0;for(;i<n;i++)if(qs[i].queueFlags&VK_QUEUE_COMPUTE_BIT)break;if(i==n)throw std::runtime_error("no compute queue");
  family=i;timing=qs[i].timestampValidBits!=0;float priority=1;VkDeviceQueueCreateInfo qi{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};qi.queueFamilyIndex=family;qi.queueCount=1;qi.pQueuePriorities=&priority;
  VkPhysicalDeviceVulkan13Features f13{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES};
  VkPhysicalDeviceVulkan12Features f12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
  VkPhysicalDeviceCooperativeMatrixFeaturesKHR fc{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR};
  VkPhysicalDeviceShaderAtomicFloatFeaturesEXT fa{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_ATOMIC_FLOAT_FEATURES_EXT};
  VkPhysicalDeviceFeatures2 f2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};f2.pNext=&f13;if(float_atomics)f13.pNext=&fa;
  if(byte_storage){f13.pNext=&f12;if(cooperative)f12.pNext=&fc;}vkGetPhysicalDeviceFeatures2(phy,&f2);
  VkPhysicalDeviceVulkan13Features enable13{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES};enable13.shaderIntegerDotProduct=f13.shaderIntegerDotProduct;
  VkPhysicalDeviceVulkan12Features enable12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
  VkPhysicalDeviceCooperativeMatrixFeaturesKHR ec{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR};
  const char* ext=VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME; const char* atExt=VK_EXT_SHADER_ATOMIC_FLOAT_EXTENSION_NAME; VkPhysicalDeviceShaderAtomicFloatFeaturesEXT ea{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_ATOMIC_FLOAT_FEATURES_EXT};
  VkDeviceCreateInfo di{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};di.pNext=&enable13;di.queueCreateInfoCount=1;di.pQueueCreateInfos=&qi;
  if(byte_storage){if(!f12.storageBuffer8BitAccess||!f12.shaderInt8)throw std::runtime_error("8-bit storage unsupported");enable13.pNext=&enable12;enable12.storageBuffer8BitAccess=VK_TRUE;enable12.shaderInt8=VK_TRUE;}
  if(cooperative){
   if(!fc.cooperativeMatrix||!f12.storageBuffer8BitAccess||!f12.shaderInt8||!f13.subgroupSizeControl||!f13.computeFullSubgroups)throw std::runtime_error("cooperative matrix/8-bit/wave32 unsupported");
   enable13.subgroupSizeControl=VK_TRUE;enable13.computeFullSubgroups=VK_TRUE;enable13.pNext=&enable12;
   enable12.storageBuffer8BitAccess=VK_TRUE;enable12.shaderInt8=VK_TRUE;enable12.pNext=&ec;ec.cooperativeMatrix=VK_TRUE;
   di.enabledExtensionCount=1;di.ppEnabledExtensionNames=&ext;
  }
  if(float_atomics){if(!fa.shaderBufferFloat32AtomicAdd)throw std::runtime_error("FP32 buffer atomic add unsupported");enable13.pNext=&ea;ea.shaderBufferFloat32AtomicAdd=VK_TRUE;di.enabledExtensionCount=1;di.ppEnabledExtensionNames=&atExt;}
  ck(vkCreateDevice(phy,&di,nullptr,&dev),"device");vkGetDeviceQueue(dev,family,0,&q);
  VkDescriptorSetLayoutBinding bindings[14]{};for(uint32_t j=0;j<slots;j++){bindings[j].binding=j;bindings[j].descriptorType=VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;bindings[j].descriptorCount=1;bindings[j].stageFlags=VK_SHADER_STAGE_COMPUTE_BIT;}
  VkDescriptorSetLayoutCreateInfo dli{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};dli.bindingCount=slots;dli.pBindings=bindings;ck(vkCreateDescriptorSetLayout(dev,&dli,nullptr,&dsl),"dsl");
  VkPushConstantRange pr{VK_SHADER_STAGE_COMPUTE_BIT,0,pcsize};VkPipelineLayoutCreateInfo pli{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};pli.setLayoutCount=1;pli.pSetLayouts=&dsl;pli.pushConstantRangeCount=1;pli.pPushConstantRanges=&pr;ck(vkCreatePipelineLayout(dev,&pli,nullptr,&pl),"layout");
  std::ifstream f(spv,std::ios::binary|std::ios::ate);if(!f)throw std::runtime_error("cannot open SPIR-V");auto sz=f.tellg();if(sz<=0||sz%4!=0)throw std::runtime_error("bad SPIR-V");std::vector<uint32_t> code(size_t(sz)/4);f.seekg(0);f.read(reinterpret_cast<char*>(code.data()),sz);
  VkShaderModuleCreateInfo si{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};si.codeSize=code.size()*4;si.pCode=code.data();VkShaderModule s;ck(vkCreateShaderModule(dev,&si,nullptr,&s),"shader");
  VkComputePipelineCreateInfo ci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};ci.stage={VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};ci.stage.stage=VK_SHADER_STAGE_COMPUTE_BIT;ci.stage.module=s;ci.stage.pName="main";VkPipelineShaderStageRequiredSubgroupSizeCreateInfo rs{VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO};rs.requiredSubgroupSize=32;if(cooperative){ci.stage.pNext=&rs;ci.stage.flags=VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT;}ci.layout=pl;ck(vkCreateComputePipelines(dev,VK_NULL_HANDLE,1,&ci,nullptr,&pipe),"pipeline");vkDestroyShaderModule(dev,s,nullptr);
  if(compact_spv){
   std::ifstream cf(compact_spv,std::ios::binary|std::ios::ate);if(!cf)throw std::runtime_error("cannot open compact SPIR-V");auto csz=cf.tellg();if(csz<=0||csz%4!=0)throw std::runtime_error("bad compact SPIR-V");
   std::vector<uint32_t> cc(size_t(csz)/4);cf.seekg(0);cf.read(reinterpret_cast<char*>(cc.data()),csz);
   si.codeSize=cc.size()*4;si.pCode=cc.data();VkShaderModule cs;ck(vkCreateShaderModule(dev,&si,nullptr,&cs),"compact shader");ci.stage.module=cs;VkResult cr=vkCreateComputePipelines(dev,VK_NULL_HANDLE,1,&ci,nullptr,&compact_pipe);vkDestroyShaderModule(dev,cs,nullptr);ck(cr,"compact pipeline");
  }
  VkDescriptorPoolSize ps{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,slots};VkDescriptorPoolCreateInfo pi{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};pi.maxSets=1;pi.poolSizeCount=1;pi.pPoolSizes=&ps;ck(vkCreateDescriptorPool(dev,&pi,nullptr,&pool),"pool");
  VkDescriptorSetAllocateInfo dai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};dai.descriptorPool=pool;dai.descriptorSetCount=1;dai.pSetLayouts=&dsl;ck(vkAllocateDescriptorSets(dev,&dai,&ds),"ds");
  VkCommandPoolCreateInfo cpi{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};cpi.queueFamilyIndex=family;cpi.flags=VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;ck(vkCreateCommandPool(dev,&cpi,nullptr,&cp),"commandpool");
  VkCommandBufferAllocateInfo cai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};cai.commandPool=cp;cai.level=VK_COMMAND_BUFFER_LEVEL_PRIMARY;cai.commandBufferCount=1;ck(vkAllocateCommandBuffers(dev,&cai,&cb),"cb");
  VkFenceCreateInfo fi{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};ck(vkCreateFence(dev,&fi,nullptr,&fence),"fence");
  if(timing){VkQueryPoolCreateInfo qpi{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};qpi.queryType=VK_QUERY_TYPE_TIMESTAMP;qpi.queryCount=2;ck(vkCreateQueryPool(dev,&qpi,nullptr,&qp),"timestamps");}
 }
 ~Ctx(){if(dev){vkDeviceWaitIdle(dev);for(auto &b:bufs)freebuf(b);if(qp)vkDestroyQueryPool(dev,qp,nullptr);if(fence)vkDestroyFence(dev,fence,nullptr);if(cp)vkDestroyCommandPool(dev,cp,nullptr);if(pool)vkDestroyDescriptorPool(dev,pool,nullptr);if(compact_pipe)vkDestroyPipeline(dev,compact_pipe,nullptr);if(pipe)vkDestroyPipeline(dev,pipe,nullptr);if(pl)vkDestroyPipelineLayout(dev,pl,nullptr);if(dsl)vkDestroyDescriptorSetLayout(dev,dsl,nullptr);vkDestroyDevice(dev,nullptr);}if(ins)vkDestroyInstance(ins,nullptr);}
 int run(const uint8_t*a,const uint8_t*b,uint32_t na,uint32_t nb,float ratio,float maxd,uint32_t*out,uint32_t*vote,double*tim){
  if(!a||!b||!out||!vote||!tim||na==0||nb<2||na>=65536||nb>=65536)return -2;
  auto start=std::chrono::steady_clock::now();
  VkDeviceSize sizes[]={VkDeviceSize(na)*128,VkDeviceSize(nb)*128,VkDeviceSize(na)*4,VkDeviceSize(nb)*4};for(int j=0;j<4;j++)alloc(bufs[j],sizes[j],j>=2);
  memcpy(bufs[0].p,a,size_t(sizes[0]));memcpy(bufs[1].p,b,size_t(sizes[1]));memset(bufs[3].p,0,size_t(sizes[3]));
  VkDescriptorBufferInfo bi[4]{};VkWriteDescriptorSet w[4]{};for(uint32_t j=0;j<4;j++){bi[j]={bufs[j].b,0,sizes[j]};w[j]={VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};w[j].dstSet=ds;w[j].dstBinding=j;w[j].descriptorCount=1;w[j].descriptorType=VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;w[j].pBufferInfo=&bi[j];}vkUpdateDescriptorSets(dev,4,w,0,nullptr);
  ck(vkResetCommandBuffer(cb,0),"reset");VkCommandBufferBeginInfo binfo{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};binfo.flags=VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;ck(vkBeginCommandBuffer(cb,&binfo),"begin");
  if(timing){vkCmdResetQueryPool(cb,qp,0,2);vkCmdWriteTimestamp(cb,VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,qp,0);}
  struct PC{uint32_t a,b;float r,d;} pc{na,nb,ratio,maxd};vkCmdBindPipeline(cb,VK_PIPELINE_BIND_POINT_COMPUTE,pipe);vkCmdBindDescriptorSets(cb,VK_PIPELINE_BIND_POINT_COMPUTE,pl,0,1,&ds,0,nullptr);vkCmdPushConstants(cb,pl,VK_SHADER_STAGE_COMPUTE_BIT,0,16,&pc);vkCmdDispatch(cb,na,1,1);
  if(timing)vkCmdWriteTimestamp(cb,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,qp,1);
  VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};mb.srcAccessMask=VK_ACCESS_SHADER_WRITE_BIT;mb.dstAccessMask=VK_ACCESS_HOST_READ_BIT;vkCmdPipelineBarrier(cb,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,VK_PIPELINE_STAGE_HOST_BIT,0,1,&mb,0,nullptr,0,nullptr);ck(vkEndCommandBuffer(cb),"end");
  ck(vkResetFences(dev,1,&fence),"fence reset");VkSubmitInfo sub{VK_STRUCTURE_TYPE_SUBMIT_INFO};sub.commandBufferCount=1;sub.pCommandBuffers=&cb;ck(vkQueueSubmit(q,1,&sub,fence),"submit");ck(vkWaitForFences(dev,1,&fence,VK_TRUE,UINT64_MAX),"wait");
  tim[0]=-1;if(timing){uint64_t ts[2];ck(vkGetQueryPoolResults(dev,qp,0,2,sizeof(ts),ts,8,VK_QUERY_RESULT_64_BIT|VK_QUERY_RESULT_WAIT_BIT),"timestamp read");tim[0]=double(ts[1]-ts[0])*props.limits.timestampPeriod/1e6;}
  auto best=(uint32_t*)bufs[2].p;auto col=(uint32_t*)bufs[3].p;*vote=0;int count=0;for(uint32_t r=0;r<na;r++){uint32_t x=best[r];if(!x)continue;(*vote)++;uint32_t c=x&65535u;if((col[c]&65535u)==r){out[2*count]=r;out[2*count+1]=c;count++;}}
  tim[1]=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count();return count;
 }
 int batch(const uint8_t*desc,const uint32_t*pairs,const uint32_t*counts,uint32_t N,uint32_t K,uint32_t P,uint32_t M,float ratio,float maxd,uint32_t*out,uint32_t*nm,uint32_t*votes,double*tim,int upload=1){
  if(!desc||!pairs||!counts||!out||!nm||!votes||!tim||!N||K<2||K>=65536||!P||!M||M>K)return -2;
  if(P>props.limits.maxComputeWorkGroupCount[0]||P>props.limits.maxComputeWorkGroupCount[1]||K>props.limits.maxComputeWorkGroupCount[0]||(cooperative&&K%64u))return -2;
  for(uint32_t i=0;i<P;i++)if(pairs[2*i]>=N||pairs[2*i+1]>=N)return -2;
  for(uint32_t i=0;i<N;i++)if(counts[i]>K)return -2;
  auto start=std::chrono::steady_clock::now();
  VkDeviceSize sizes[]={VkDeviceSize(N)*K*128,VkDeviceSize(P)*8,VkDeviceSize(N)*4,VkDeviceSize(P)*K*4,VkDeviceSize(P)*K*4,VkDeviceSize(P)*M*8,VkDeviceSize(P)*8};
  const int slots=compact_pipe?7:5;
  for(int j=0;j<slots;j++){if(sizes[j]>props.limits.maxStorageBufferRange||(compact_pipe&&sizes[j]>=VkDeviceSize(1ull<<31)))throw std::runtime_error("batch storage buffer exceeds device range");alloc(bufs[j],sizes[j],compact_pipe?j>=5:j>=3);}
  if(upload){memcpy(bufs[0].p,desc,size_t(sizes[0]));memcpy(bufs[2].p,counts,size_t(sizes[2]));}memcpy(bufs[1].p,pairs,size_t(sizes[1]));memset(bufs[4].p,0,size_t(sizes[4]));
  VkDescriptorBufferInfo bi[7]{};VkWriteDescriptorSet w[7]{};for(uint32_t j=0;j<uint32_t(slots);j++){bi[j]={bufs[j].b,0,sizes[j]};w[j]={VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};w[j].dstSet=ds;w[j].dstBinding=j;w[j].descriptorCount=1;w[j].descriptorType=VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;w[j].pBufferInfo=&bi[j];}vkUpdateDescriptorSets(dev,slots,w,0,nullptr);
  ck(vkResetCommandBuffer(cb,0),"reset");VkCommandBufferBeginInfo binfo{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};binfo.flags=VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;ck(vkBeginCommandBuffer(cb,&binfo),"begin");
  if(timing){vkCmdResetQueryPool(cb,qp,0,2);vkCmdWriteTimestamp(cb,VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,qp,0);}
  struct PC{uint32_t K,P;float r,d;uint32_t M;} pc{K,P,ratio,maxd,M};vkCmdBindPipeline(cb,VK_PIPELINE_BIND_POINT_COMPUTE,pipe);vkCmdBindDescriptorSets(cb,VK_PIPELINE_BIND_POINT_COMPUTE,pl,0,1,&ds,0,nullptr);vkCmdPushConstants(cb,pl,VK_SHADER_STAGE_COMPUTE_BIT,0,16,&pc);vkCmdDispatch(cb,cooperative?K/16u:K,P,1);
  if(compact_pipe){
   VkMemoryBarrier b{VK_STRUCTURE_TYPE_MEMORY_BARRIER};b.srcAccessMask=VK_ACCESS_SHADER_WRITE_BIT;b.dstAccessMask=VK_ACCESS_SHADER_READ_BIT;vkCmdPipelineBarrier(cb,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,0,1,&b,0,nullptr,0,nullptr);
   vkCmdBindPipeline(cb,VK_PIPELINE_BIND_POINT_COMPUTE,compact_pipe);vkCmdPushConstants(cb,pl,VK_SHADER_STAGE_COMPUTE_BIT,0,20,&pc);vkCmdDispatch(cb,P,1,1);
  }
  if(timing)vkCmdWriteTimestamp(cb,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,qp,1);
  VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};mb.srcAccessMask=VK_ACCESS_SHADER_WRITE_BIT;mb.dstAccessMask=VK_ACCESS_HOST_READ_BIT;vkCmdPipelineBarrier(cb,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,VK_PIPELINE_STAGE_HOST_BIT,0,1,&mb,0,nullptr,0,nullptr);ck(vkEndCommandBuffer(cb),"end");
  ck(vkResetFences(dev,1,&fence),"fence reset");VkSubmitInfo sub{VK_STRUCTURE_TYPE_SUBMIT_INFO};sub.commandBufferCount=1;sub.pCommandBuffers=&cb;ck(vkQueueSubmit(q,1,&sub,fence),"submit");ck(vkWaitForFences(dev,1,&fence,VK_TRUE,UINT64_MAX),"wait");
  tim[0]=-1;if(timing){uint64_t ts[2];ck(vkGetQueryPoolResults(dev,qp,0,2,sizeof(ts),ts,8,VK_QUERY_RESULT_64_BIT|VK_QUERY_RESULT_WAIT_BIT),"timestamp read");tim[0]=double(ts[1]-ts[0])*props.limits.timestampPeriod/1e6;}
  if(compact_pipe){
   auto pairsOut=(const uint32_t*)bufs[5].p;auto totals=(const uint32_t*)bufs[6].p;
   for(uint32_t p=0;p<P;p++){
    uint32_t n=totals[2*p],v=totals[2*p+1];if(n>K||v>K||n>v)throw std::runtime_error("invalid compact match counts");
    votes[p]=v;nm[p]=n;memcpy(out+size_t(p)*M*2,pairsOut+size_t(p)*M*2,size_t(std::min(n,M))*8);
   }
  }else{
  auto best=(uint32_t*)bufs[3].p;auto col=(uint32_t*)bufs[4].p;
  for(uint32_t p=0;p<P;p++){uint32_t v=0,n=0;for(uint32_t r=0;r<K;r++){uint32_t x=best[size_t(p)*K+r];if(!x)continue;v++;uint32_t c=x&65535u;if((col[size_t(p)*K+c]&65535u)==r){if(n<M){out[(size_t(p)*M+n)*2]=r;out[(size_t(p)*M+n)*2+1]=c;}n++;}}votes[p]=v;nm[p]=n;}
  }
  tim[1]=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count();return 0;
 }
};
static thread_local std::string err;
API const char* fs_vk_error(){return err.c_str();}
API void* fs_vk_create(const char* spv){try{return new Ctx(spv);}catch(const std::exception&e){err=e.what();return nullptr;}}
API const char* fs_vk_device(void*p){return static_cast<Ctx*>(p)->props.deviceName;}
API void fs_vk_destroy(void*p){delete static_cast<Ctx*>(p);}
API int fs_vk_match(void*p,const uint8_t*a,const uint8_t*b,uint32_t na,uint32_t nb,float ratio,float maxd,uint32_t*out,uint32_t*vote,double*tim){try{return static_cast<Ctx*>(p)->run(a,b,na,nb,ratio,maxd,out,vote,tim);}catch(const std::exception&e){err=e.what();return -1;}}

API void* fs_vk_batch_create(const char* spv){try{return new Ctx(spv,5);}catch(const std::exception&e){err=e.what();return nullptr;}}
API void* fs_vk_batch_create_compact(const char*spv,const char*post){try{return new Ctx(spv,7,20,post);}catch(const std::exception&e){err=e.what();return nullptr;}}
API int fs_vk_batch(void*p,const uint8_t*d,const uint32_t*q,const uint32_t*c,uint32_t N,uint32_t K,uint32_t P,uint32_t M,float r,float md,uint32_t*out,uint32_t*nm,uint32_t*votes,double*tim,int upload=1){try{return static_cast<Ctx*>(p)->batch(d,q,c,N,K,P,M,r,md,out,nm,votes,tim,upload);}catch(const std::exception&e){err=e.what();return -1;}}

struct SiftCtx:Ctx{
 VkPipeline detect{},select{},describe{};
 static std::string shader(const char*dir,const char*file){return std::string(dir)+"/"+file;}
 VkPipeline load(const std::string &path){
  std::ifstream f(path,std::ios::binary|std::ios::ate);if(!f)throw std::runtime_error("cannot open "+path);auto sz=f.tellg();if(sz<=0||sz%4!=0)throw std::runtime_error("bad SPIR-V");std::vector<uint32_t> code(size_t(sz)/4);f.seekg(0);f.read(reinterpret_cast<char*>(code.data()),sz);
  VkShaderModuleCreateInfo si{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};si.codeSize=code.size()*4;si.pCode=code.data();VkShaderModule s;ck(vkCreateShaderModule(dev,&si,nullptr,&s),"shader");
  VkComputePipelineCreateInfo ci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};ci.stage={VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};ci.stage.stage=VK_SHADER_STAGE_COMPUTE_BIT;ci.stage.module=s;ci.stage.pName="main";ci.layout=pl;VkPipeline p{};VkResult r=vkCreateComputePipelines(dev,VK_NULL_HANDLE,1,&ci,nullptr,&p);vkDestroyShaderModule(dev,s,nullptr);ck(r,"pipeline");return p;
 }
 SiftCtx(const char*dir):Ctx(shader(dir,"sift_blur.spv").c_str(),12,64){detect=load(shader(dir,"sift_detect.spv"));select=load(shader(dir,"sift_select.spv"));describe=load(shader(dir,"sift_describe.spv"));}
 ~SiftCtx(){if(dev){vkDeviceWaitIdle(dev);if(detect)vkDestroyPipeline(dev,detect,nullptr);if(select)vkDestroyPipeline(dev,select,nullptr);if(describe)vkDestroyPipeline(dev,describe,nullptr);}}
 struct PC{int B,W,H,K,M,npix,o,ow,oh,prevw,g_off,prev_off;float peak,edge;int maxOri,pad;};
 int extract(const uint8_t*src,const int*sz,int B,int W,int H,int K,float peak,float edge,int ori,float*kp,uint8_t*desc,uint32_t*cnt,double*tim){
  if(!src||!sz||!kp||!desc||!cnt||!tim||B<1||W<24||H<24||K<1||K>32768||ori<1||ori>2)return -2;
  auto start=std::chrono::steady_clock::now();
  for(int i=0;i<B;i++)if(sz[2*i]<24||sz[2*i]>W||sz[2*i+1]<24||sz[2*i+1]>H)return -2;
  int M=std::max(4*K,16384),no=0,npix=0;int oct[8][3]{};uint32_t config[228]{};
  uint64_t off=0;for(;no<7&&(std::min(W,H)>>no)>=24;no++){if(off>UINT32_MAX)return -2;oct[no][0]=W>>no;oct[no][1]=H>>no;oct[no][2]=int(off);off+=uint64_t(oct[no][0])*oct[no][1]*B;}
  if(off*6>INT32_MAX)return -2;npix=int(off);
  for(int f=0;f<2;f++)for(int i=0;i<6;i++){
   double sg=1.6*std::pow(2.,i/3.),b=f?.5:1.6,v=sg*sg-b*b,sd=v>1e-9?std::sqrt(v):0.;int r=std::min(15,sd>0?int(std::ceil(3*sd)):0);
   config[192+f*6+i]=r;double sum=0;for(int k=-r;k<=r;k++)sum+=sd>0?std::exp(-k*k/(2*sd*sd)):1.;
   for(int k=0;k<=r;k++){float x=float((sd>0?std::exp(-k*k/(2*sd*sd)):1.)/sum);memcpy(&config[(f*6+i)*16+k],&x,4);}
  }
  for(int i=0;i<8;i++)for(int j=0;j<3;j++)config[204+3*i+j]=oct[i][j];
  VkDeviceSize n=VkDeviceSize(B)*W*H;
  VkDeviceSize sizes[]={((n+3)&~VkDeviceSize(3)),VkDeviceSize(npix)*6*4,VkDeviceSize(B)*8,VkDeviceSize(B)*M*16,VkDeviceSize(B)*4,VkDeviceSize(B)*1024*4,VkDeviceSize(B)*K*16,VkDeviceSize(B)*4,VkDeviceSize(B)*K*16,VkDeviceSize(B)*K*128,VkDeviceSize(B)*4,sizeof(config)};
  for(int j=0;j<12;j++){if(sizes[j]>props.limits.maxStorageBufferRange)throw std::runtime_error("SIFT storage range exceeded");alloc(bufs[j],sizes[j],j>=8&&j<=10);}
  memcpy(bufs[0].p,src,size_t(n));memcpy(bufs[2].p,sz,size_t(sizes[2]));memcpy(bufs[11].p,config,sizeof(config));
  for(int j: {4,5,7,8,9,10})memset(bufs[j].p,0,size_t(sizes[j]));
  VkDescriptorBufferInfo bi[12]{};VkWriteDescriptorSet w[12]{};for(uint32_t j=0;j<12;j++){bi[j]={bufs[j].b,0,sizes[j]};w[j]={VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};w[j].dstSet=ds;w[j].dstBinding=j;w[j].descriptorCount=1;w[j].descriptorType=VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;w[j].pBufferInfo=&bi[j];}vkUpdateDescriptorSets(dev,12,w,0,nullptr);
  ck(vkResetCommandBuffer(cb,0),"reset");VkCommandBufferBeginInfo binfo{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};binfo.flags=VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;ck(vkBeginCommandBuffer(cb,&binfo),"begin");
  if(timing){vkCmdResetQueryPool(cb,qp,0,2);vkCmdWriteTimestamp(cb,VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,qp,0);}
  PC pc{B,W,H,K,M,npix,0,0,0,0,0,0,peak,edge,ori,0};
  auto dispatch=[&](VkPipeline p,uint32_t x,uint32_t y,uint32_t z){
   vkCmdBindPipeline(cb,VK_PIPELINE_BIND_POINT_COMPUTE,p);vkCmdBindDescriptorSets(cb,VK_PIPELINE_BIND_POINT_COMPUTE,pl,0,1,&ds,0,nullptr);vkCmdPushConstants(cb,pl,VK_SHADER_STAGE_COMPUTE_BIT,0,sizeof(pc),&pc);vkCmdDispatch(cb,x,y,z);
   VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};mb.srcAccessMask=VK_ACCESS_SHADER_WRITE_BIT;mb.dstAccessMask=VK_ACCESS_SHADER_READ_BIT|VK_ACCESS_SHADER_WRITE_BIT;vkCmdPipelineBarrier(cb,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,0,1,&mb,0,nullptr,0,nullptr);
  };
  for(int o=0;o<no;o++){pc.o=o;pc.ow=oct[o][0];pc.oh=oct[o][1];pc.g_off=oct[o][2];pc.prevw=o?oct[o-1][0]:0;pc.prev_off=o?oct[o-1][2]+3*npix:0;dispatch(pipe,(pc.ow+31)/32,(pc.oh+31)/32,B);dispatch(detect,(pc.ow+31)/32,(pc.oh+7)/8,B);}
  dispatch(select,B,1,1);dispatch(describe,K,B,1);
  if(timing)vkCmdWriteTimestamp(cb,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,qp,1);
  VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};mb.srcAccessMask=VK_ACCESS_SHADER_WRITE_BIT;mb.dstAccessMask=VK_ACCESS_HOST_READ_BIT;vkCmdPipelineBarrier(cb,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,VK_PIPELINE_STAGE_HOST_BIT,0,1,&mb,0,nullptr,0,nullptr);ck(vkEndCommandBuffer(cb),"end");
  ck(vkResetFences(dev,1,&fence),"fence reset");VkSubmitInfo sub{VK_STRUCTURE_TYPE_SUBMIT_INFO};sub.commandBufferCount=1;sub.pCommandBuffers=&cb;ck(vkQueueSubmit(q,1,&sub,fence),"submit");ck(vkWaitForFences(dev,1,&fence,VK_TRUE,UINT64_MAX),"wait");
  tim[0]=-1;if(timing){uint64_t ts[2];ck(vkGetQueryPoolResults(dev,qp,0,2,sizeof(ts),ts,8,VK_QUERY_RESULT_64_BIT|VK_QUERY_RESULT_WAIT_BIT),"timestamp read");tim[0]=double(ts[1]-ts[0])*props.limits.timestampPeriod/1e6;}
  memcpy(kp,bufs[8].p,size_t(sizes[8]));memcpy(desc,bufs[9].p,size_t(sizes[9]));for(int i=0;i<B;i++)cnt[i]=std::min(uint32_t(K),((uint32_t*)bufs[10].p)[i]);
  tim[1]=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count();return 0;
 }
};
API void* fs_vk_sift_create(const char*dir){try{return new SiftCtx(dir);}catch(const std::exception&e){err=e.what();return nullptr;}}
API void fs_vk_sift_destroy(void*p){delete static_cast<SiftCtx*>(p);}
API int fs_vk_sift(void*p,const uint8_t*src,const int*sz,int B,int W,int H,int K,float peak,float edge,int ori,float*kp,uint8_t*d,uint32_t*c,double*t){try{return static_cast<SiftCtx*>(p)->extract(src,sz,B,W,H,K,peak,edge,ori,kp,d,c,t);}catch(const std::exception&e){err=e.what();return -1;}}



struct TrackCtx:Ctx{
 TrackCtx(const char*path):Ctx(path,6,32){}
 int tracks(uint32_t*L,uint32_t n,const uint32_t*p,const uint32_t*m,const uint32_t*inl,const uint32_t*nm,const uint32_t*use,uint32_t K,uint32_t M,uint32_t P,double*tim){
  if(!L||!p||!m||!inl||!nm||!use||!tim||!n||!K||!M||!P)return -2;
  auto start=std::chrono::steady_clock::now();uint64_t total=uint64_t(P)*M;if(total>UINT32_MAX)return -2;
  if((n+255u)/256u>props.limits.maxComputeWorkGroupCount[0]||(total+255u)/256u>props.limits.maxComputeWorkGroupCount[0])return -2;
  VkDeviceSize sizes[]={VkDeviceSize(n)*4,VkDeviceSize(P)*8,total*8,total*4,VkDeviceSize(P)*4,VkDeviceSize(P)*4};
  for(int j=0;j<6;j++){if(sizes[j]>props.limits.maxStorageBufferRange)throw std::runtime_error("track storage range exceeded");alloc(bufs[j],sizes[j],j==0);}
  const uint32_t* d[]={nullptr,p,m,inl,nm,use};for(int j=1;j<6;j++)memcpy(bufs[j].p,d[j],size_t(sizes[j]));
  VkDescriptorBufferInfo bi[6]{};VkWriteDescriptorSet w[6]{};for(uint32_t j=0;j<6;j++){bi[j]={bufs[j].b,0,sizes[j]};w[j]={VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};w[j].dstSet=ds;w[j].dstBinding=j;w[j].descriptorCount=1;w[j].descriptorType=VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;w[j].pBufferInfo=&bi[j];}vkUpdateDescriptorSets(dev,6,w,0,nullptr);
  ck(vkResetCommandBuffer(cb,0),"reset");VkCommandBufferBeginInfo binfo{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};binfo.flags=VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;ck(vkBeginCommandBuffer(cb,&binfo),"begin");
  if(timing){vkCmdResetQueryPool(cb,qp,0,2);vkCmdWriteTimestamp(cb,VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,qp,0);}
  uint32_t pc[]={n,K,M,P,0,0,0,0};vkCmdBindPipeline(cb,VK_PIPELINE_BIND_POINT_COMPUTE,pipe);vkCmdBindDescriptorSets(cb,VK_PIPELINE_BIND_POINT_COMPUTE,pl,0,1,&ds,0,nullptr);
  for(uint32_t mode=0;mode<3;mode++){
   pc[4]=mode;vkCmdPushConstants(cb,pl,VK_SHADER_STAGE_COMPUTE_BIT,0,sizeof(pc),pc);vkCmdDispatch(cb,uint32_t(((mode==1?total:n)+255)/256),1,1);
   VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};mb.srcAccessMask=VK_ACCESS_SHADER_WRITE_BIT;mb.dstAccessMask=VK_ACCESS_SHADER_READ_BIT|VK_ACCESS_SHADER_WRITE_BIT;vkCmdPipelineBarrier(cb,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,0,1,&mb,0,nullptr,0,nullptr);
  }
  if(timing)vkCmdWriteTimestamp(cb,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,qp,1);
  VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};mb.srcAccessMask=VK_ACCESS_SHADER_WRITE_BIT;mb.dstAccessMask=VK_ACCESS_HOST_READ_BIT;vkCmdPipelineBarrier(cb,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,VK_PIPELINE_STAGE_HOST_BIT,0,1,&mb,0,nullptr,0,nullptr);ck(vkEndCommandBuffer(cb),"end");
  ck(vkResetFences(dev,1,&fence),"fence reset");VkSubmitInfo sub{VK_STRUCTURE_TYPE_SUBMIT_INFO};sub.commandBufferCount=1;sub.pCommandBuffers=&cb;ck(vkQueueSubmit(q,1,&sub,fence),"submit");ck(vkWaitForFences(dev,1,&fence,VK_TRUE,UINT64_MAX),"wait");
  tim[0]=-1;if(timing){uint64_t ts[2];ck(vkGetQueryPoolResults(dev,qp,0,2,sizeof(ts),ts,8,VK_QUERY_RESULT_64_BIT|VK_QUERY_RESULT_WAIT_BIT),"timestamp read");tim[0]=double(ts[1]-ts[0])*props.limits.timestampPeriod/1e6;}
  memcpy(L,bufs[0].p,size_t(sizes[0]));tim[1]=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count();return 0;
 }
};
API void* fs_vk_tracks_create(const char*spv){try{return new TrackCtx(spv);}catch(const std::exception&e){err=e.what();return nullptr;}}
API void fs_vk_tracks_destroy(void*p){delete static_cast<TrackCtx*>(p);}
API int fs_vk_tracks(void*p,uint32_t*L,uint32_t n,const uint32_t*pairs,const uint32_t*m,const uint32_t*inl,const uint32_t*nm,const uint32_t*use,uint32_t K,uint32_t M,uint32_t P,double*tim){try{return static_cast<TrackCtx*>(p)->tracks(L,n,pairs,m,inl,nm,use,K,M,P,tim);}catch(const std::exception&e){err=e.what();return -1;}}

struct TwoViewCtx:Ctx{
 TwoViewCtx(const char*path):Ctx(path,14,40){}
 int solve(const float*kp,const float*foc,const float*pp,const int*pairs,const int*matches,const int*nm,int N,int K,int M,int P,int Q,float thr,int hyps,const int*sel,float fscale,const float*fsv,float*R,float*t,int*ninl,float*ang,float*score,uint32_t*inl,double*tim){
  if(!kp||!foc||!pp||!pairs||!matches||!nm||!R||!t||!ninl||!ang||!score||!tim||N<1||K<1||M<1||P<1||Q<1||hyps<1||hyps>32||thr<=0||fscale<=0)return -2;
  if(!sel&&Q!=P)return -2;for(int i=0;i<Q;i++)if(sel&&(sel[i]<0||sel[i]>=P))return -2;
  for(int i=0;i<N;i++)if(!(foc[i]>0)||!std::isfinite(foc[i]))return -2;for(int i=0;i<Q;i++)if(fsv&&(!(fsv[i]>0)||!std::isfinite(fsv[i])))return -2;
  for(int i=0;i<P;i++){if(pairs[2*i]<0||pairs[2*i]>=N||pairs[2*i+1]<0||pairs[2*i+1]>=N||nm[i]<0||nm[i]>M)return -2;for(int j=0;j<nm[i];j++){auto v=matches+(size_t(i)*M+j)*2;if(v[0]<0||v[0]>=K||v[1]<0||v[1]>=K)return -2;}}
  auto start=std::chrono::steady_clock::now();
  VkDeviceSize sizes[]={VkDeviceSize(N)*K*16,VkDeviceSize(N)*4,VkDeviceSize(N)*8,VkDeviceSize(P)*8,VkDeviceSize(P)*M*8,VkDeviceSize(P)*4,VkDeviceSize(Q)*36,VkDeviceSize(Q)*12,VkDeviceSize(Q)*4,VkDeviceSize(Q)*4,VkDeviceSize(Q)*4,inl?VkDeviceSize(Q)*M*4:4,sel?VkDeviceSize(Q)*4:4,fsv?VkDeviceSize(Q)*4:4};
  for(int j=0;j<14;j++){if(sizes[j]>props.limits.maxStorageBufferRange)throw std::runtime_error("two-view storage range exceeded");alloc(bufs[j],sizes[j],j>=6&&j<=11);}
  const void* inputs[]={kp,foc,pp,pairs,matches,nm,nullptr,nullptr,nullptr,nullptr,nullptr,nullptr,sel,fsv};
  for(int j=0;j<14;j++){if(inputs[j])memcpy(bufs[j].p,inputs[j],size_t(sizes[j]));else if(j>=6)memset(bufs[j].p,0,size_t(sizes[j]));}
  VkDescriptorBufferInfo bi[14]{};VkWriteDescriptorSet w[14]{};for(uint32_t j=0;j<14;j++){bi[j]={bufs[j].b,0,sizes[j]};w[j]={VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};w[j].dstSet=ds;w[j].dstBinding=j;w[j].descriptorCount=1;w[j].descriptorType=VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;w[j].pBufferInfo=&bi[j];}vkUpdateDescriptorSets(dev,14,w,0,nullptr);
  struct PC{int K,M,hyps,hasInl;float thr,fscale;int hasSel,hasFsv,qbase,pad;};PC pc{K,M,hyps,inl!=nullptr,thr,fscale,sel!=nullptr,fsv!=nullptr,0,0};
  double gpu=0;
  // Separate bounded submissions rather than a single very long dispatch.
  for(int base=0;base<Q;base+=256){
   pc.qbase=base;ck(vkResetCommandBuffer(cb,0),"reset");VkCommandBufferBeginInfo binfo{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};binfo.flags=VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;ck(vkBeginCommandBuffer(cb,&binfo),"begin");
   if(timing){vkCmdResetQueryPool(cb,qp,0,2);vkCmdWriteTimestamp(cb,VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,qp,0);}
   vkCmdBindPipeline(cb,VK_PIPELINE_BIND_POINT_COMPUTE,pipe);vkCmdBindDescriptorSets(cb,VK_PIPELINE_BIND_POINT_COMPUTE,pl,0,1,&ds,0,nullptr);vkCmdPushConstants(cb,pl,VK_SHADER_STAGE_COMPUTE_BIT,0,sizeof(pc),&pc);vkCmdDispatch(cb,uint32_t(std::min(256,Q-base)),1,1);
   if(timing)vkCmdWriteTimestamp(cb,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,qp,1);
   VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};mb.srcAccessMask=VK_ACCESS_SHADER_WRITE_BIT;mb.dstAccessMask=VK_ACCESS_HOST_READ_BIT;vkCmdPipelineBarrier(cb,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,VK_PIPELINE_STAGE_HOST_BIT,0,1,&mb,0,nullptr,0,nullptr);ck(vkEndCommandBuffer(cb),"end");
   ck(vkResetFences(dev,1,&fence),"fence reset");VkSubmitInfo sub{VK_STRUCTURE_TYPE_SUBMIT_INFO};sub.commandBufferCount=1;sub.pCommandBuffers=&cb;ck(vkQueueSubmit(q,1,&sub,fence),"submit");ck(vkWaitForFences(dev,1,&fence,VK_TRUE,UINT64_MAX),"wait");
   if(timing){uint64_t ts[2];ck(vkGetQueryPoolResults(dev,qp,0,2,sizeof(ts),ts,8,VK_QUERY_RESULT_64_BIT|VK_QUERY_RESULT_WAIT_BIT),"timestamp read");gpu+=double(ts[1]-ts[0])*props.limits.timestampPeriod/1e6;}
  }
  void* outputs[]={R,t,ninl,ang,score,inl};for(int j=0;j<6;j++)if(outputs[j])memcpy(outputs[j],bufs[j+6].p,size_t(sizes[j+6]));
  tim[0]=timing?gpu:-1;tim[1]=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count();return 0;
 }
};
API void* fs_vk_twoview_create(const char*spv){try{return new TwoViewCtx(spv);}catch(const std::exception&e){err=e.what();return nullptr;}}
API void fs_vk_twoview_destroy(void*p){delete static_cast<TwoViewCtx*>(p);}
API int fs_vk_twoview(void*p,const float*kp,const float*foc,const float*pp,const int*pairs,const int*m,const int*nm,int N,int K,int M,int P,int Q,float thr,int hyps,const int*sel,float fs,const float*fsv,float*R,float*t,int*n,float*a,float*s,uint32_t*inl,double*tim){try{return static_cast<TwoViewCtx*>(p)->solve(kp,foc,pp,pairs,m,nm,N,K,M,P,Q,thr,hyps,sel,fs,fsv,R,t,n,a,s,inl,tim);}catch(const std::exception&e){err=e.what();return -1;}}

struct DenseCtx:Ctx{
 DenseCtx(const char*p):Ctx(p,7,36){}
 int solve(const uint8_t*rgb,int N,int W,int H,const float*cam,const int*size,const int*nbr,int V,const int*optr,const float*obs,int S,float step,int hyp,uint32_t seed,float*out,double*tim){
  if(!rgb||!cam||!size||!nbr||!optr||!obs||!out||!tim||N<1||W<8||H<8||V<2||V>4||S<1||hyp<2||hyp>1024||step<=0||optr[0]!=0||optr[N]<0)return -2;
  for(int i=0;i<N;i++){if(size[2*i]<=2*(3*step+2)+1||size[2*i+1]<=2*(3*step+2)+1||size[2*i]>W||size[2*i+1]>H||optr[i+1]<optr[i]||cam[14*i+12]<=0||cam[14*i+13]<=0)return -2;for(int j=0;j<V;j++)if(nbr[i*V+j]>=N||nbr[i*V+j]<-1)return -2;}
  auto start=std::chrono::steady_clock::now();
  VkDeviceSize sizes[]={VkDeviceSize(N)*3*W*H,VkDeviceSize(N)*14*4,VkDeviceSize(N)*2*4,VkDeviceSize(N)*V*4,VkDeviceSize(N+1)*4,std::max(VkDeviceSize(4),VkDeviceSize(optr[N])*3*4),VkDeviceSize(N)*S*5*4};
  for(int j=0;j<7;j++){if(sizes[j]>props.limits.maxStorageBufferRange)throw std::runtime_error("dense storage range exceeded");alloc(bufs[j],sizes[j],j==6);}
  const void*inputs[]={rgb,cam,size,nbr,optr,obs};
  for(int j=0;j<6;j++){if(j==5&&optr[N]==0)memset(bufs[j].p,0,size_t(sizes[j]));else memcpy(bufs[j].p,inputs[j],size_t(sizes[j]));}
  memset(bufs[6].p,0,size_t(sizes[6]));
  VkDescriptorBufferInfo bi[7]{};VkWriteDescriptorSet wr[7]{};for(uint32_t j=0;j<7;j++){bi[j]={bufs[j].b,0,sizes[j]};wr[j]={VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};wr[j].dstSet=ds;wr[j].dstBinding=j;wr[j].descriptorCount=1;wr[j].descriptorType=VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;wr[j].pBufferInfo=&bi[j];}vkUpdateDescriptorSets(dev,7,wr,0,nullptr);
  struct PC{int N,W,H,V,S,hyp;uint32_t seed;int base;float step;};PC pc{N,W,H,V,S,hyp,seed,0,step};
  double gpu=0;int total=N*S;
  for(int base=0;base<total;base+=16384){pc.base=base;ck(vkResetCommandBuffer(cb,0),"reset");VkCommandBufferBeginInfo binfo{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};binfo.flags=VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;ck(vkBeginCommandBuffer(cb,&binfo),"begin");
   if(timing){vkCmdResetQueryPool(cb,qp,0,2);vkCmdWriteTimestamp(cb,VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,qp,0);}
   vkCmdBindPipeline(cb,VK_PIPELINE_BIND_POINT_COMPUTE,pipe);vkCmdBindDescriptorSets(cb,VK_PIPELINE_BIND_POINT_COMPUTE,pl,0,1,&ds,0,nullptr);vkCmdPushConstants(cb,pl,VK_SHADER_STAGE_COMPUTE_BIT,0,sizeof(pc),&pc);vkCmdDispatch(cb,uint32_t((std::min(16384,total-base)+127)/128),1,1);
   if(timing)vkCmdWriteTimestamp(cb,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,qp,1);
   VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};mb.srcAccessMask=VK_ACCESS_SHADER_WRITE_BIT;mb.dstAccessMask=VK_ACCESS_HOST_READ_BIT;vkCmdPipelineBarrier(cb,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,VK_PIPELINE_STAGE_HOST_BIT,0,1,&mb,0,nullptr,0,nullptr);ck(vkEndCommandBuffer(cb),"end");
   ck(vkResetFences(dev,1,&fence),"fence reset");VkSubmitInfo sub{VK_STRUCTURE_TYPE_SUBMIT_INFO};sub.commandBufferCount=1;sub.pCommandBuffers=&cb;ck(vkQueueSubmit(q,1,&sub,fence),"submit");ck(vkWaitForFences(dev,1,&fence,VK_TRUE,UINT64_MAX),"wait");
   if(timing){uint64_t ts[2];ck(vkGetQueryPoolResults(dev,qp,0,2,sizeof(ts),ts,8,VK_QUERY_RESULT_64_BIT|VK_QUERY_RESULT_WAIT_BIT),"timestamp read");gpu+=double(ts[1]-ts[0])*props.limits.timestampPeriod/1e6;}
  }
  memcpy(out,bufs[6].p,size_t(sizes[6]));tim[0]=timing?gpu:-1;tim[1]=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count();return 0;
 }
};
API void* fs_vk_dense_create(const char*p){try{return new DenseCtx(p);}catch(const std::exception&e){err=e.what();return nullptr;}}
API void fs_vk_dense_destroy(void*p){delete static_cast<DenseCtx*>(p);}
API int fs_vk_dense(void*p,const uint8_t*rgb,int N,int W,int H,const float*cam,const int*size,const int*nbr,int V,const int*optr,const float*obs,int S,float step,int hyp,uint32_t seed,float*out,double*tim){try{return static_cast<DenseCtx*>(p)->solve(rgb,N,W,H,cam,size,nbr,V,optr,obs,S,step,hyp,seed,out,tim);}catch(const std::exception&e){err=e.what();return -1;}}

// Experimental InstantGS training loss: 3x3 SSIM coefficients + packed half2 gradient.
// Both passes use one command buffer and GPU-owned intermediate coefficients.
struct IgsLossCtx:Ctx{
 VkPipeline grad{};
 IgsLossCtx(const char*mp,const char*gp):Ctx(mp,4,40){
  std::ifstream f(gp,std::ios::binary|std::ios::ate);if(!f)throw std::runtime_error("cannot open gradient SPIR-V");auto sz=f.tellg();
  if(sz<=0||sz%4!=0)throw std::runtime_error("bad gradient SPIR-V");
  std::vector<uint32_t>code(size_t(sz)/4);f.seekg(0);f.read(reinterpret_cast<char*>(code.data()),sz);
  VkShaderModuleCreateInfo si{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};si.codeSize=code.size()*4;si.pCode=code.data();VkShaderModule m;ck(vkCreateShaderModule(dev,&si,nullptr,&m),"gradient module");
  VkComputePipelineCreateInfo ci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};ci.stage={VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};ci.stage.stage=VK_SHADER_STAGE_COMPUTE_BIT;ci.stage.module=m;ci.stage.pName="main";ci.layout=pl;
  VkResult rc=vkCreateComputePipelines(dev,VK_NULL_HANDLE,1,&ci,nullptr,&grad);vkDestroyShaderModule(dev,m,nullptr);ck(rc,"gradient pipeline");
 }
 ~IgsLossCtx(){if(grad)vkDestroyPipeline(dev,grad,nullptr);}
 int run(const uint32_t*pix,const uint8_t*target,int N,int C,int H,int W,float C1,float C2,float l1,float dssim,float l2,float scale,uint32_t*out,double*tim){
  if(!pix||!target||!out||!tim||N<1||C<1||H<1||W<1||C1<=0||C2<=0)return -2;
  uint64_t n=uint64_t(N)*C*H*W,np=uint64_t(N)*C*((H+1)/2)*W;
  if(n>INT32_MAX||np>INT32_MAX||(n+127)/128>props.limits.maxComputeWorkGroupCount[0]||(np+127)/128>props.limits.maxComputeWorkGroupCount[0])return -2;
  auto start=std::chrono::steady_clock::now();
  VkDeviceSize sizes[]={np*4,n,n*16,np*4};for(int j=0;j<4;j++){if(sizes[j]>props.limits.maxStorageBufferRange)return -2;alloc(bufs[j],sizes[j],j==3);}
  memcpy(bufs[0].p,pix,size_t(sizes[0]));memcpy(bufs[1].p,target,size_t(sizes[1]));
  VkDescriptorBufferInfo bi[4]{};VkWriteDescriptorSet wr[4]{};
  for(uint32_t j=0;j<4;j++){bi[j]={bufs[j].b,0,sizes[j]};wr[j]={VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};wr[j].dstSet=ds;wr[j].dstBinding=j;wr[j].descriptorCount=1;wr[j].descriptorType=VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;wr[j].pBufferInfo=&bi[j];}vkUpdateDescriptorSets(dev,4,wr,0,nullptr);
  struct PC{int N,C,H,W;float C1,C2,l1,dssim,l2,scale;};PC pc{N,C,H,W,C1,C2,l1,dssim,l2,scale};
  ck(vkResetCommandBuffer(cb,0),"reset");VkCommandBufferBeginInfo binfo{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};binfo.flags=VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;ck(vkBeginCommandBuffer(cb,&binfo),"begin");
  if(timing){vkCmdResetQueryPool(cb,qp,0,2);vkCmdWriteTimestamp(cb,VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,qp,0);}
  vkCmdBindDescriptorSets(cb,VK_PIPELINE_BIND_POINT_COMPUTE,pl,0,1,&ds,0,nullptr);vkCmdPushConstants(cb,pl,VK_SHADER_STAGE_COMPUTE_BIT,0,sizeof(pc),&pc);
  vkCmdBindPipeline(cb,VK_PIPELINE_BIND_POINT_COMPUTE,pipe);vkCmdDispatch(cb,uint32_t((n+127)/128),1,1);
  VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};mb.srcAccessMask=VK_ACCESS_SHADER_WRITE_BIT;mb.dstAccessMask=VK_ACCESS_SHADER_READ_BIT;vkCmdPipelineBarrier(cb,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,0,1,&mb,0,nullptr,0,nullptr);
  vkCmdBindPipeline(cb,VK_PIPELINE_BIND_POINT_COMPUTE,grad);vkCmdDispatch(cb,uint32_t((np+127)/128),1,1);
  if(timing)vkCmdWriteTimestamp(cb,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,qp,1);
  mb.dstAccessMask=VK_ACCESS_HOST_READ_BIT;vkCmdPipelineBarrier(cb,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,VK_PIPELINE_STAGE_HOST_BIT,0,1,&mb,0,nullptr,0,nullptr);ck(vkEndCommandBuffer(cb),"end");
  ck(vkResetFences(dev,1,&fence),"reset fence");VkSubmitInfo sub{VK_STRUCTURE_TYPE_SUBMIT_INFO};sub.commandBufferCount=1;sub.pCommandBuffers=&cb;ck(vkQueueSubmit(q,1,&sub,fence),"submit");ck(vkWaitForFences(dev,1,&fence,VK_TRUE,UINT64_MAX),"wait");
  tim[0]=-1;if(timing){uint64_t ts[2];ck(vkGetQueryPoolResults(dev,qp,0,2,sizeof(ts),ts,8,VK_QUERY_RESULT_64_BIT|VK_QUERY_RESULT_WAIT_BIT),"timestamp read");tim[0]=double(ts[1]-ts[0])*props.limits.timestampPeriod/1e6;}
  memcpy(out,bufs[3].p,size_t(sizes[3]));tim[1]=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count();return 0;
 }
};
API void* fs_vk_igs_loss_create(const char*m,const char*g){try{return new IgsLossCtx(m,g);}catch(const std::exception&e){err=e.what();return nullptr;}}
API void fs_vk_igs_loss_destroy(void*p){delete static_cast<IgsLossCtx*>(p);}
API int fs_vk_igs_loss(void*p,const uint32_t*pix,const uint8_t*target,int N,int C,int H,int W,float c1,float c2,float l1,float dssim,float l2,float scale,uint32_t*out,double*tim){try{return static_cast<IgsLossCtx*>(p)->run(pix,target,N,C,H,W,c1,c2,l1,dssim,l2,scale,out,tim);}catch(const std::exception&e){err=e.what();return -1;}}


// Experimental native InstantGS EMA residual commit/rescale kernel.
struct IgsEmaCtx:Ctx{
 IgsEmaCtx(const char*p):Ctx(p,4,16){}
 int run(float*op,float*sc,uint32_t*opr,uint32_t*scr,int N,int mode,float weight,double*tim){
  if(!op||!sc||!opr||!scr||!tim||N<=0||N>INT32_MAX/3||(mode!=0&&mode!=1)||!std::isfinite(weight))return -2;
  uint32_t n=uint32_t(N),items=mode==0?n:(3*n+1)/2;
  if((items+255)/256>props.limits.maxComputeWorkGroupCount[0])return -2;
  auto start=std::chrono::steady_clock::now();
  VkDeviceSize sizes[]={VkDeviceSize(n)*4,VkDeviceSize(n)*12,VkDeviceSize((n+1)/2)*4,VkDeviceSize((3*n+1)/2)*4};
  void* data[]={op,sc,opr,scr};
  for(int j=0;j<4;j++){if(sizes[j]>props.limits.maxStorageBufferRange)return -2;alloc(bufs[j],sizes[j],true);memcpy(bufs[j].p,data[j],size_t(sizes[j]));}
  VkDescriptorBufferInfo bi[4]{};VkWriteDescriptorSet wr[4]{};
  for(uint32_t j=0;j<4;j++){bi[j]={bufs[j].b,0,sizes[j]};wr[j]={VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};wr[j].dstSet=ds;wr[j].dstBinding=j;wr[j].descriptorCount=1;wr[j].descriptorType=VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;wr[j].pBufferInfo=&bi[j];}vkUpdateDescriptorSets(dev,4,wr,0,nullptr);
  struct PC{int n,mode;float weight;int pad;};PC pc{N,mode,weight,0};
  ck(vkResetCommandBuffer(cb,0),"reset");VkCommandBufferBeginInfo binfo{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};binfo.flags=VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;ck(vkBeginCommandBuffer(cb,&binfo),"begin");
  if(timing){vkCmdResetQueryPool(cb,qp,0,2);vkCmdWriteTimestamp(cb,VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,qp,0);}
  vkCmdBindPipeline(cb,VK_PIPELINE_BIND_POINT_COMPUTE,pipe);vkCmdBindDescriptorSets(cb,VK_PIPELINE_BIND_POINT_COMPUTE,pl,0,1,&ds,0,nullptr);vkCmdPushConstants(cb,pl,VK_SHADER_STAGE_COMPUTE_BIT,0,sizeof(pc),&pc);vkCmdDispatch(cb,(items+255)/256,1,1);
  if(timing)vkCmdWriteTimestamp(cb,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,qp,1);
  VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};mb.srcAccessMask=VK_ACCESS_SHADER_WRITE_BIT;mb.dstAccessMask=VK_ACCESS_HOST_READ_BIT;vkCmdPipelineBarrier(cb,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,VK_PIPELINE_STAGE_HOST_BIT,0,1,&mb,0,nullptr,0,nullptr);ck(vkEndCommandBuffer(cb),"end");
  ck(vkResetFences(dev,1,&fence),"reset fence");VkSubmitInfo sub{VK_STRUCTURE_TYPE_SUBMIT_INFO};sub.commandBufferCount=1;sub.pCommandBuffers=&cb;ck(vkQueueSubmit(q,1,&sub,fence),"submit");ck(vkWaitForFences(dev,1,&fence,VK_TRUE,UINT64_MAX),"wait");
  tim[0]=-1;if(timing){uint64_t ts[2];ck(vkGetQueryPoolResults(dev,qp,0,2,sizeof(ts),ts,8,VK_QUERY_RESULT_64_BIT|VK_QUERY_RESULT_WAIT_BIT),"timestamp read");tim[0]=double(ts[1]-ts[0])*props.limits.timestampPeriod/1e6;}
  for(int j=0;j<4;j++)memcpy(data[j],bufs[j].p,size_t(sizes[j]));tim[1]=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count();return 0;
 }
};
API void* fs_vk_igs_ema_create(const char*p){try{return new IgsEmaCtx(p);}catch(const std::exception&e){err=e.what();return nullptr;}}
API void fs_vk_igs_ema_destroy(void*p){delete static_cast<IgsEmaCtx*>(p);}
API int fs_vk_igs_ema(void*p,float*op,float*sc,uint32_t*opr,uint32_t*scr,int N,int mode,float w,double*tim){try{return static_cast<IgsEmaCtx*>(p)->run(op,sc,opr,scr,N,mode,w,tim);}catch(const std::exception&e){err=e.what();return -1;}}


// Projected-splat reference compositing and adjoint, FP32 buffer atomic add.
struct IgsRasterRefCtx:Ctx{
 IgsRasterRefCtx(const char*spv):Ctx(spv,6,32){}
 int run(const float*par,int N,const uint32_t*off,const uint32_t*keys,int P,int W,int H,const float*bg,const float*ig,float*rgb,float*grad,int mode,double*tim){
  if(!par||!off||!keys||!bg||!rgb||!grad||!tim||N<1||P<1||W<1||H<1||(mode!=0&&mode!=1)||(mode==1&&!ig))return -2;
  uint64_t ntx=(uint64_t(W)+15)/16,nty=(uint64_t(H)+15)/16,nt=ntx*nty,np=uint64_t(W)*H*3;
  if(nt>INT32_MAX||np>INT32_MAX||N>INT32_MAX/10||off[0]!=0||off[nt]!=uint32_t(P))return -2;
  for(uint64_t j=0;j<nt;j++)if(off[j]>off[j+1])return -2;
  for(int j=0;j<P;j++)if(keys[j]>=uint32_t(N))return -2;
  auto start=std::chrono::steady_clock::now();VkDeviceSize sizes[]={VkDeviceSize(N)*40,(nt+1)*4,VkDeviceSize(P)*4,np*4,np*4,VkDeviceSize(N)*40};
  for(int j=0;j<6;j++){if(sizes[j]>props.limits.maxStorageBufferRange)return -2;alloc(bufs[j],sizes[j],j>=3);}
  memcpy(bufs[0].p,par,size_t(sizes[0]));memcpy(bufs[1].p,off,size_t(sizes[1]));memcpy(bufs[2].p,keys,size_t(sizes[2]));
  if(mode==1)memcpy(bufs[4].p,ig,size_t(sizes[4]));else memset(bufs[4].p,0,size_t(sizes[4]));memset(bufs[5].p,0,size_t(sizes[5]));
  VkDescriptorBufferInfo bi[6]{};VkWriteDescriptorSet wr[6]{};
  for(uint32_t j=0;j<6;j++){bi[j]={bufs[j].b,0,sizes[j]};wr[j]={VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};wr[j].dstSet=ds;wr[j].dstBinding=j;wr[j].descriptorCount=1;wr[j].descriptorType=VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;wr[j].pBufferInfo=&bi[j];}vkUpdateDescriptorSets(dev,6,wr,0,nullptr);
  struct PC{uint32_t w,h,ntx,mode;float br,bg,bb;uint32_t pad;};PC pc{uint32_t(W),uint32_t(H),uint32_t(ntx),uint32_t(mode),bg[0],bg[1],bg[2],0};
  ck(vkResetCommandBuffer(cb,0),"reset");VkCommandBufferBeginInfo binfo{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};binfo.flags=VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;ck(vkBeginCommandBuffer(cb,&binfo),"begin");
  if(timing){vkCmdResetQueryPool(cb,qp,0,2);vkCmdWriteTimestamp(cb,VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,qp,0);}
  vkCmdBindPipeline(cb,VK_PIPELINE_BIND_POINT_COMPUTE,pipe);vkCmdBindDescriptorSets(cb,VK_PIPELINE_BIND_POINT_COMPUTE,pl,0,1,&ds,0,nullptr);vkCmdPushConstants(cb,pl,VK_SHADER_STAGE_COMPUTE_BIT,0,sizeof(pc),&pc);vkCmdDispatch(cb,(W+7)/8,(H+7)/8,1);
  if(timing)vkCmdWriteTimestamp(cb,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,qp,1);
  VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};mb.srcAccessMask=VK_ACCESS_SHADER_WRITE_BIT;mb.dstAccessMask=VK_ACCESS_HOST_READ_BIT;vkCmdPipelineBarrier(cb,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,VK_PIPELINE_STAGE_HOST_BIT,0,1,&mb,0,nullptr,0,nullptr);ck(vkEndCommandBuffer(cb),"end");
  ck(vkResetFences(dev,1,&fence),"reset fence");VkSubmitInfo sub{VK_STRUCTURE_TYPE_SUBMIT_INFO};sub.commandBufferCount=1;sub.pCommandBuffers=&cb;ck(vkQueueSubmit(q,1,&sub,fence),"submit");ck(vkWaitForFences(dev,1,&fence,VK_TRUE,UINT64_MAX),"wait");
  tim[0]=-1;if(timing){uint64_t ts[2];ck(vkGetQueryPoolResults(dev,qp,0,2,sizeof(ts),ts,8,VK_QUERY_RESULT_64_BIT|VK_QUERY_RESULT_WAIT_BIT),"timestamp read");tim[0]=double(ts[1]-ts[0])*props.limits.timestampPeriod/1e6;}
  if(mode==0)memcpy(rgb,bufs[3].p,size_t(sizes[3]));else memcpy(grad,bufs[5].p,size_t(sizes[5]));tim[1]=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count();return 0;
 }
};
API void* fs_vk_igs_raster_create(const char*spv){try{return new IgsRasterRefCtx(spv);}catch(const std::exception&e){err=e.what();return nullptr;}}
API void fs_vk_igs_raster_destroy(void*p){delete static_cast<IgsRasterRefCtx*>(p);}
API int fs_vk_igs_raster(void*p,const float*par,int N,const uint32_t*off,const uint32_t*keys,int P,int W,int H,const float*bg,const float*ig,float*rgb,float*grad,int mode,double*tim){try{return static_cast<IgsRasterRefCtx*>(p)->run(par,N,off,keys,P,W,H,bg,ig,rgb,grad,mode,tim);}catch(const std::exception&e){err=e.what();return -1;}}

// Native direct Schur global positioning builder and backsubstitution, no dense-GEMM shortcut yet.
struct GpDirectCtx:Ctx{
 GpDirectCtx(const char*spv):Ctx(spv,14,24){}
 int run(const int*ptr,const int*oc,const float*ov,const float*c,const float*X,const float*d,int nt,int N,int no,float lam,float hub,float*S,float*rhs,float*diag,float*Vi,float*cost,const float*dc,float*X2,float*d2,int mode,double*tim){
  if(!ptr||!oc||!ov||!c||!X||!d||!S||!rhs||!diag||!Vi||!cost||!dc||!X2||!d2||!tim||nt<1||N<1||no<1||N>INT32_MAX/3||ptr[0]!=0||ptr[nt]!=no||(mode!=0&&mode!=1)||lam<0||hub<=0)return -2;
  int n3=N*3;if(uint64_t(n3)*n3>INT32_MAX||uint64_t(nt)*9>INT32_MAX||uint64_t(no)*3>INT32_MAX)return -2;
  for(int i=0;i<nt;i++){if(ptr[i]>ptr[i+1]||ptr[i]<0||ptr[i+1]>no)return -2;for(int j=ptr[i];j<ptr[i+1];j++)if(oc[j]<0||oc[j]>=N||(j>ptr[i]&&oc[j]<=oc[j-1]))return -2;}
  auto start=std::chrono::steady_clock::now();VkDeviceSize sz[]={VkDeviceSize(nt+1)*4,VkDeviceSize(no)*4,VkDeviceSize(no)*12,VkDeviceSize(n3)*4,VkDeviceSize(nt)*12,VkDeviceSize(no)*4,VkDeviceSize(n3)*n3*4,VkDeviceSize(n3)*4,VkDeviceSize(n3)*4,VkDeviceSize(nt)*36,VkDeviceSize(nt)*4,VkDeviceSize(n3)*4,VkDeviceSize(nt)*12,VkDeviceSize(no)*4};
  const void*in[]={ptr,oc,ov,c,X,d};for(int j=0;j<14;j++){if(sz[j]>props.limits.maxStorageBufferRange)return -2;alloc(bufs[j],sz[j],j>=6);if(j<6)memcpy(bufs[j].p,in[j],size_t(sz[j]));}
  if(mode==0){for(int j=6;j<=10;j++)memset(bufs[j].p,0,size_t(sz[j]));}else{memcpy(bufs[9].p,Vi,size_t(sz[9]));memcpy(bufs[11].p,dc,size_t(sz[11]));}
  VkDescriptorBufferInfo bi[14]{};VkWriteDescriptorSet wr[14]{};for(uint32_t j=0;j<14;j++){bi[j]={bufs[j].b,0,sz[j]};wr[j]={VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};wr[j].dstSet=ds;wr[j].dstBinding=j;wr[j].descriptorCount=1;wr[j].descriptorType=VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;wr[j].pBufferInfo=&bi[j];}vkUpdateDescriptorSets(dev,14,wr,0,nullptr);
  struct PC{int nt,n3,mode,pad;float lam,hub;};PC pc{nt,n3,mode,0,lam,hub};
  ck(vkResetCommandBuffer(cb,0),"reset");VkCommandBufferBeginInfo binfo{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};binfo.flags=VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;ck(vkBeginCommandBuffer(cb,&binfo),"begin");if(timing){vkCmdResetQueryPool(cb,qp,0,2);vkCmdWriteTimestamp(cb,VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,qp,0);}
  vkCmdBindPipeline(cb,VK_PIPELINE_BIND_POINT_COMPUTE,pipe);vkCmdBindDescriptorSets(cb,VK_PIPELINE_BIND_POINT_COMPUTE,pl,0,1,&ds,0,nullptr);vkCmdPushConstants(cb,pl,VK_SHADER_STAGE_COMPUTE_BIT,0,sizeof(pc),&pc);vkCmdDispatch(cb,(nt+127)/128,1,1);
  if(timing)vkCmdWriteTimestamp(cb,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,qp,1);VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};mb.srcAccessMask=VK_ACCESS_SHADER_WRITE_BIT;mb.dstAccessMask=VK_ACCESS_HOST_READ_BIT;vkCmdPipelineBarrier(cb,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,VK_PIPELINE_STAGE_HOST_BIT,0,1,&mb,0,nullptr,0,nullptr);ck(vkEndCommandBuffer(cb),"end");ck(vkResetFences(dev,1,&fence),"reset fence");VkSubmitInfo sub{VK_STRUCTURE_TYPE_SUBMIT_INFO};sub.commandBufferCount=1;sub.pCommandBuffers=&cb;ck(vkQueueSubmit(q,1,&sub,fence),"submit");ck(vkWaitForFences(dev,1,&fence,VK_TRUE,UINT64_MAX),"wait");
  tim[0]=-1;if(timing){uint64_t ts[2];ck(vkGetQueryPoolResults(dev,qp,0,2,sizeof(ts),ts,8,VK_QUERY_RESULT_64_BIT|VK_QUERY_RESULT_WAIT_BIT),"timestamp read");tim[0]=double(ts[1]-ts[0])*props.limits.timestampPeriod/1e6;}
  if(mode==0){void*out[]={S,rhs,diag,Vi,cost};for(int j=6;j<=10;j++)memcpy(out[j-6],bufs[j].p,size_t(sz[j]));}else{memcpy(X2,bufs[12].p,size_t(sz[12]));memcpy(d2,bufs[13].p,size_t(sz[13]));}
  tim[1]=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count();return 0;
 }
};
API void* fs_vk_gp_create(const char*spv){try{return new GpDirectCtx(spv);}catch(const std::exception&e){err=e.what();return nullptr;}}
API void fs_vk_gp_destroy(void*p){delete static_cast<GpDirectCtx*>(p);}
API int fs_vk_gp(void*p,const int*ptr,const int*oc,const float*ov,const float*c,const float*X,const float*d,int nt,int N,int no,float lam,float hub,float*S,float*rhs,float*diag,float*Vi,float*cost,const float*dc,float*X2,float*d2,int mode,double*tim){try{return static_cast<GpDirectCtx*>(p)->run(ptr,oc,ov,c,X,d,nt,N,no,lam,hub,S,rhs,diag,Vi,cost,dc,X2,d2,mode,tim);}catch(const std::exception&e){err=e.what();return -1;}}
