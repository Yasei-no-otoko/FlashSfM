// Derived from FlashSfM csrc/match.cu; Apache-2.0.
#include <vulkan/vulkan.h>
#include <chrono>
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
 VkDescriptorSetLayout dsl{}; VkPipelineLayout pl{};VkPipeline pipe{};VkDescriptorPool pool{};VkDescriptorSet ds{};VkCommandPool cp{};VkCommandBuffer cb{};VkFence fence{};VkQueryPool qp{};bool timing=false;
 struct Buf{VkBuffer b{};VkDeviceMemory m{};void* p{};VkDeviceSize n{};};
 Buf bufs[4]{};
 void freebuf(Buf &b){if(b.p)vkUnmapMemory(dev,b.m);if(b.b)vkDestroyBuffer(dev,b.b,nullptr);if(b.m)vkFreeMemory(dev,b.m,nullptr);b={};}
 void alloc(Buf& b,VkDeviceSize n){
  if(b.n>=n)return;freebuf(b);b.n=n;
  VkBufferCreateInfo ci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};ci.size=n;ci.usage=VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;ci.sharingMode=VK_SHARING_MODE_EXCLUSIVE;
  ck(vkCreateBuffer(dev,&ci,nullptr,&b.b),"buffer");VkMemoryRequirements req;vkGetBufferMemoryRequirements(dev,b.b,&req);
  uint32_t idx=UINT32_MAX;int score=-1;
  for(uint32_t i=0;i<mem.memoryTypeCount;i++){auto f=mem.memoryTypes[i].propertyFlags; if((req.memoryTypeBits&(1u<<i))&&(f&(VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT|VK_MEMORY_PROPERTY_HOST_COHERENT_BIT))==(VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT|VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)){
   int s=((f&VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)?2:0)+((f&VK_MEMORY_PROPERTY_HOST_CACHED_BIT)?1:0);if(s>score){score=s;idx=i;}
  }}
  if(idx==UINT32_MAX)throw std::runtime_error("no coherent mapped buffer memory");
  VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};ai.allocationSize=req.size;ai.memoryTypeIndex=idx;
  ck(vkAllocateMemory(dev,&ai,nullptr,&b.m),"alloc");ck(vkBindBufferMemory(dev,b.b,b.m,0),"bind");ck(vkMapMemory(dev,b.m,0,VK_WHOLE_SIZE,0,&b.p),"map");
 }
 Ctx(const char* spv){
  VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};app.apiVersion=VK_API_VERSION_1_2;VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};ici.pApplicationInfo=&app;ck(vkCreateInstance(&ici,nullptr,&ins),"instance");
  uint32_t n=0;ck(vkEnumeratePhysicalDevices(ins,&n,nullptr),"enumerate");std::vector<VkPhysicalDevice> devs(n);ck(vkEnumeratePhysicalDevices(ins,&n,devs.data()),"enumerate");
  for(auto d:devs){VkPhysicalDeviceProperties p;vkGetPhysicalDeviceProperties(d,&p);if(p.vendorID==0x1002){phy=d;props=p;break;}}if(!phy)throw std::runtime_error("AMD Vulkan device not found");
  vkGetPhysicalDeviceMemoryProperties(phy,&mem);vkGetPhysicalDeviceQueueFamilyProperties(phy,&n,nullptr);std::vector<VkQueueFamilyProperties> qs(n);vkGetPhysicalDeviceQueueFamilyProperties(phy,&n,qs.data());
  uint32_t i=0;for(;i<n;i++)if(qs[i].queueFlags&VK_QUEUE_COMPUTE_BIT)break;if(i==n)throw std::runtime_error("no compute queue");
  family=i;timing=qs[i].timestampValidBits!=0;float priority=1;VkDeviceQueueCreateInfo qi{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};qi.queueFamilyIndex=family;qi.queueCount=1;qi.pQueuePriorities=&priority;
  VkDeviceCreateInfo di{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};di.queueCreateInfoCount=1;di.pQueueCreateInfos=&qi;ck(vkCreateDevice(phy,&di,nullptr,&dev),"device");vkGetDeviceQueue(dev,family,0,&q);
  VkDescriptorSetLayoutBinding bindings[4]{};for(uint32_t j=0;j<4;j++){bindings[j].binding=j;bindings[j].descriptorType=VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;bindings[j].descriptorCount=1;bindings[j].stageFlags=VK_SHADER_STAGE_COMPUTE_BIT;}
  VkDescriptorSetLayoutCreateInfo dli{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};dli.bindingCount=4;dli.pBindings=bindings;ck(vkCreateDescriptorSetLayout(dev,&dli,nullptr,&dsl),"dsl");
  VkPushConstantRange pr{VK_SHADER_STAGE_COMPUTE_BIT,0,16};VkPipelineLayoutCreateInfo pli{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};pli.setLayoutCount=1;pli.pSetLayouts=&dsl;pli.pushConstantRangeCount=1;pli.pPushConstantRanges=&pr;ck(vkCreatePipelineLayout(dev,&pli,nullptr,&pl),"layout");
  std::ifstream f(spv,std::ios::binary|std::ios::ate);if(!f)throw std::runtime_error("cannot open SPIR-V");auto sz=f.tellg();if(sz<=0||sz%4!=0)throw std::runtime_error("bad SPIR-V");std::vector<uint32_t> code(size_t(sz)/4);f.seekg(0);f.read(reinterpret_cast<char*>(code.data()),sz);
  VkShaderModuleCreateInfo si{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};si.codeSize=code.size()*4;si.pCode=code.data();VkShaderModule s;ck(vkCreateShaderModule(dev,&si,nullptr,&s),"shader");
  VkComputePipelineCreateInfo ci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};ci.stage={VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};ci.stage.stage=VK_SHADER_STAGE_COMPUTE_BIT;ci.stage.module=s;ci.stage.pName="main";ci.layout=pl;ck(vkCreateComputePipelines(dev,VK_NULL_HANDLE,1,&ci,nullptr,&pipe),"pipeline");vkDestroyShaderModule(dev,s,nullptr);
  VkDescriptorPoolSize ps{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,4};VkDescriptorPoolCreateInfo pi{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};pi.maxSets=1;pi.poolSizeCount=1;pi.pPoolSizes=&ps;ck(vkCreateDescriptorPool(dev,&pi,nullptr,&pool),"pool");
  VkDescriptorSetAllocateInfo dai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};dai.descriptorPool=pool;dai.descriptorSetCount=1;dai.pSetLayouts=&dsl;ck(vkAllocateDescriptorSets(dev,&dai,&ds),"ds");
  VkCommandPoolCreateInfo cpi{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};cpi.queueFamilyIndex=family;cpi.flags=VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;ck(vkCreateCommandPool(dev,&cpi,nullptr,&cp),"commandpool");
  VkCommandBufferAllocateInfo cai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};cai.commandPool=cp;cai.level=VK_COMMAND_BUFFER_LEVEL_PRIMARY;cai.commandBufferCount=1;ck(vkAllocateCommandBuffers(dev,&cai,&cb),"cb");
  VkFenceCreateInfo fi{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};ck(vkCreateFence(dev,&fi,nullptr,&fence),"fence");
  if(timing){VkQueryPoolCreateInfo qpi{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};qpi.queryType=VK_QUERY_TYPE_TIMESTAMP;qpi.queryCount=2;ck(vkCreateQueryPool(dev,&qpi,nullptr,&qp),"timestamps");}
 }
 ~Ctx(){if(dev){vkDeviceWaitIdle(dev);for(auto &b:bufs)freebuf(b);if(qp)vkDestroyQueryPool(dev,qp,nullptr);if(fence)vkDestroyFence(dev,fence,nullptr);if(cp)vkDestroyCommandPool(dev,cp,nullptr);if(pool)vkDestroyDescriptorPool(dev,pool,nullptr);if(pipe)vkDestroyPipeline(dev,pipe,nullptr);if(pl)vkDestroyPipelineLayout(dev,pl,nullptr);if(dsl)vkDestroyDescriptorSetLayout(dev,dsl,nullptr);vkDestroyDevice(dev,nullptr);}if(ins)vkDestroyInstance(ins,nullptr);}
 int run(const uint8_t*a,const uint8_t*b,uint32_t na,uint32_t nb,float ratio,float maxd,uint32_t*out,uint32_t*vote,double*tim){
  if(!a||!b||!out||!vote||!tim||na==0||nb<2||na>=65536||nb>=65536)return -2;
  auto start=std::chrono::steady_clock::now();
  VkDeviceSize sizes[]={VkDeviceSize(na)*128,VkDeviceSize(nb)*128,VkDeviceSize(na)*4,VkDeviceSize(nb)*4};for(int j=0;j<4;j++)alloc(bufs[j],sizes[j]);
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
};
static thread_local std::string err;
API const char* fs_vk_error(){return err.c_str();}
API void* fs_vk_create(const char* spv){try{return new Ctx(spv);}catch(const std::exception&e){err=e.what();return nullptr;}}
API const char* fs_vk_device(void*p){return static_cast<Ctx*>(p)->props.deviceName;}
API void fs_vk_destroy(void*p){delete static_cast<Ctx*>(p);}
API int fs_vk_match(void*p,const uint8_t*a,const uint8_t*b,uint32_t na,uint32_t nb,float ratio,float maxd,uint32_t*out,uint32_t*vote,double*tim){try{return static_cast<Ctx*>(p)->run(a,b,na,nb,ratio,maxd,out,vote,tim);}catch(const std::exception&e){err=e.what();return -1;}}
