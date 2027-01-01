// Apache-2.0. Physical device budget query only; no VkDevice, allocation or dispatch.
#include <vulkan/vulkan.h>
#include <cstdint>
#include <cstring>
#include <vector>
#include <algorithm>
#ifdef _WIN32
#define API extern "C" __declspec(dllexport)
#else
#define API extern "C" __attribute__((visibility("default")))
#endif
struct Probe {
    VkInstance instance{};
    VkPhysicalDevice device{};
    ~Probe(){if(instance)vkDestroyInstance(instance,nullptr);}
};
struct Snapshot {
    uint64_t heap_budget;
    uint64_t heap_usage;
    uint64_t heap_free;
    uint64_t max_allocation;
    uint32_t max_storage_range;
    uint32_t max_x,max_y,max_z;
    uint32_t eligible_heaps;
    uint32_t budget_available;
};
API void* fs_mem_probe_create(){
    auto p=new Probe;
    VkApplicationInfo ai{VK_STRUCTURE_TYPE_APPLICATION_INFO};
    ai.apiVersion=VK_API_VERSION_1_3;
    VkInstanceCreateInfo ci{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};ci.pApplicationInfo=&ai;
    if(vkCreateInstance(&ci,nullptr,&p->instance)!=VK_SUCCESS){delete p;return nullptr;}
    uint32_t n=0;
    if(vkEnumeratePhysicalDevices(p->instance,&n,nullptr)!=VK_SUCCESS || !n){delete p;return nullptr;}
    std::vector<VkPhysicalDevice> devs(n);
    if(vkEnumeratePhysicalDevices(p->instance,&n,devs.data())!=VK_SUCCESS){delete p;return nullptr;}
    for(auto d:devs){VkPhysicalDeviceProperties prop{};vkGetPhysicalDeviceProperties(d,&prop);
        if(prop.vendorID==0x1002){p->device=d;break;}}
    if(!p->device){delete p;return nullptr;}
    return p;
}
API void fs_mem_probe_destroy(void* handle){delete static_cast<Probe*>(handle);}
API int fs_mem_probe_snapshot(void* handle, Snapshot* out) {
    if(!handle||!out)return -1;*out={};
    auto* p=static_cast<Probe*>(handle);
    VkPhysicalDeviceMaintenance3Properties m3{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_3_PROPERTIES};
    VkPhysicalDeviceProperties2 prop{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};prop.pNext=&m3;
    vkGetPhysicalDeviceProperties2(p->device,&prop);
    out->max_allocation=m3.maxMemoryAllocationSize;
    out->max_storage_range=prop.properties.limits.maxStorageBufferRange;
    out->max_x=prop.properties.limits.maxComputeWorkGroupCount[0];
    out->max_y=prop.properties.limits.maxComputeWorkGroupCount[1];
    out->max_z=prop.properties.limits.maxComputeWorkGroupCount[2];
    uint32_t n=0;if(vkEnumerateDeviceExtensionProperties(p->device,nullptr,&n,nullptr)!=VK_SUCCESS)return -2;
    std::vector<VkExtensionProperties> ex(n);
    if(vkEnumerateDeviceExtensionProperties(p->device,nullptr,&n,ex.data())!=VK_SUCCESS)return -2;
    const bool has=std::any_of(ex.begin(),ex.end(),[](const auto& x){return !std::strcmp(x.extensionName,VK_EXT_MEMORY_BUDGET_EXTENSION_NAME);});
    VkPhysicalDeviceMemoryBudgetPropertiesEXT b{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT};
    VkPhysicalDeviceMemoryProperties2 mp{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PROPERTIES_2};if(has)mp.pNext=&b;
    vkGetPhysicalDeviceMemoryProperties2(p->device,&mp);
    // No VkBuffer has been created, so memoryTypeBits is unknown: conservatively
    // consider every compatible coherent host-visible heap, not their sum.
    bool used[VK_MAX_MEMORY_HEAPS]={};
    const auto& mem=mp.memoryProperties;
    for(uint32_t i=0;i<mem.memoryTypeCount;i++){
        const auto& t=mem.memoryTypes[i];
        if((t.propertyFlags&(VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT|VK_MEMORY_PROPERTY_HOST_COHERENT_BIT))==(VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT|VK_MEMORY_PROPERTY_HOST_COHERENT_BIT))used[t.heapIndex]=true;
    }
    uint64_t free=UINT64_MAX;
    for(uint32_t i=0;i<mem.memoryHeapCount;i++)if(used[i]){
        out->eligible_heaps++;
        if(has){
            const uint64_t f=b.heapBudget[i]>b.heapUsage[i]?b.heapBudget[i]-b.heapUsage[i]:0;
            if(f<free){free=f;out->heap_budget=b.heapBudget[i];out->heap_usage=b.heapUsage[i];}
        }
    }
    out->budget_available=has&&out->eligible_heaps>0&&free!=UINT64_MAX;
    if(out->budget_available)out->heap_free=free;
    return 0;
}
