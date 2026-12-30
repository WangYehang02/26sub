// Exact, stable doubled midranks on all nodes. Only the metric prefix uses labels.
// CPU and GPU both consume the same float64 score arrays. No approximated neighbors.
#include <cuda_runtime.h>
#include <cub/cub.cuh>
#include <cstdint>
#include <cstdio>
#include <algorithm>
#include <vector>
#include <cmath>
using U=unsigned;
using L=unsigned long long;
using namespace std;
constexpr int BS=256;
#define TRY(x) do {cudaError_t err=(x);if(err!=cudaSuccess){fprintf(stderr,"cuda error line %d: %s\n",__LINE__,cudaGetErrorString(err));return __LINE__;}} while(0)
struct Total{double ap,loss,sa,sl;int nt,ng;};
struct Plus{
__host__ __device__ Total operator()(const Total& a,const Total& b) const{
    return {a.ap+b.ap,a.loss+b.loss,a.sa+b.sa,a.sl+b.sl,a.nt+b.nt,a.ng+b.ng};
}};
__global__ void natural(int *p,int n){int i=blockIdx.x*blockDim.x+threadIdx.x;if(i<n)p[i]=i;}
__global__ void reorder(const U *pri,const int* order,U*out,int n){
    int i=blockIdx.x*blockDim.x+threadIdx.x;if(i<n)out[i]=pri[order[i]];
}
__global__ void pack(const int *idx,const int8_t* y,L *bits,int a,int b,int n){
    int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=n)return;
    int r=idx[i];bits[i]=(r==a||r==b||y[r]<0)?0:((L(y[r])<<32)+1);
}
// Find exact inclusive endpoints in the descending sorted sequence.
template<typename T> __device__ inline void span(const T* k,int i,int n,int& l,int& r){
    l=i;r=i;
    T v=k[i];
    if(i && k[i-1]==v){
        int hi=i-1; l=0;
        while(l<hi){int mid=(l+hi)/2; if(k[mid]>v)l=mid+1;else hi=mid;}
    }
    if(i+1<n && k[i+1]==v){
        int hi=n-1;r=i+1;
        while(r<hi){int mid=(r+hi+1)/2; if(k[mid]<v)hi=mid-1;else r=mid;}
    }
}
template<typename T> __global__ void reduce_group(const T *k,const int* idx,const L* prefix,U* pri, Total* part,int n){
    int i=blockIdx.x*BS+threadIdx.x;
    Total value={0.,0.,0.,0.,0,0};
    if(i<n){
        int first,last;span(k,i,n,first,last);
        if(pri)pri[idx[i]]+=U(2*n-2-first-last);
        L f=first?prefix[first-1]:0, t=prefix[last];
        int before=f>>32,nb=U(f)-before,p=t>>32,ne=U(t)-p;
        if(i==first && t!=f){
            int size=U(t)-U(f);
            value.ng=1;value.nt=(size>1?size:0);
            int pos=p-before;
            value.ap=double(pos)*double(p)/U(t);
            value.loss=double(pos)*(double(nb)+ne)/2.;
        }
        if(!pri){
            L e=prefix[i];
            if((e>>32)>(i?(prefix[i-1]>>32):0)){
                value.sa=double(e>>32)/U(e);value.sl=U(e)-(e>>32);
            }
        }
    }
    using Red=cub::BlockReduce<Total,BS>;
    __shared__ typename Red::TempStorage mem;
    Total r=Red(mem).Reduce(value,Plus());
    if(!threadIdx.x)part[blockIdx.x]=r;
}
__global__ void finish(const Total* part,Total* out,int blocks){
    Total v={0.,0.,0.,0.,0,0};
    for(int i=threadIdx.x;i<blocks;i+=BS)v=Plus()(v,part[i]);
    using Red=cub::BlockReduce<Total,BS>;
    __shared__ typename Red::TempStorage mem;
    Total res=Red(mem).Reduce(v,Plus());
    if(!threadIdx.x)*out=res;
}
struct Buffer{
    int n,blocks;
    double *x,*xsort;
    int *natural_ids,*tie,*order;
    int8_t *labels;
    U *priority,*priority_sort,*reindexed;
    L *prefix;
    Total* partial,*results;
    void* storage;
    size_t bytes=0,allocated=0,peak=0;
    vector<void*> pointers;
    template<class T> int alloc(T*& dest,size_t count){
        size_t sz=count*sizeof(T);TRY(cudaMalloc((void**)&dest,sz));
        allocated+=sz;pointers.push_back(dest);return 0;
    }
    ~Buffer(){for(void* p:pointers)cudaFree(p);}
    int init(int m,int* host_tie,const int8_t* y){
        n=m;blocks=(n+BS-1)/BS;
        if(alloc(x,n)||alloc(xsort,n)||alloc(natural_ids,n)||alloc(tie,n)||alloc(order,n)||
           alloc(labels,n)||alloc(priority,n)||alloc(priority_sort,n)||alloc(reindexed,n)||
           alloc(prefix,n)||alloc(partial,blocks)||alloc(results,6))return 1;
        natural<<<blocks,BS>>>(natural_ids,n);
        TRY(cudaMemcpy(tie,host_tie,sizeof(int)*n,cudaMemcpyHostToDevice));
        TRY(cudaMemcpy(labels,y,n,cudaMemcpyHostToDevice));
        size_t tmp=0;
        TRY(cub::DeviceRadixSort::SortPairsDescending(nullptr,tmp,x,xsort,natural_ids,order,n));
        bytes=max(tmp,bytes);
        TRY(cub::DeviceRadixSort::SortPairsDescending(nullptr,tmp,reindexed,priority_sort,tie,order,n));
        bytes=max(tmp,bytes);
        TRY(cub::DeviceScan::InclusiveSum(nullptr,tmp,prefix,prefix,n));
        bytes=max(tmp,bytes);
        TRY(cudaMalloc(&storage,bytes));pointers.push_back(storage);allocated+=bytes;
        return 0;
    }
    template<class T> int step(T* input,T* sorted,int* ids,U* pri,int a,int b,int dest){
        size_t s=bytes;
        TRY(cub::DeviceRadixSort::SortPairsDescending(storage,s,input,sorted,ids,order,n));
        pack<<<blocks,BS>>>(order,labels,prefix,a,b,n);
        s=bytes;TRY(cub::DeviceScan::InclusiveSum(storage,s,prefix,prefix,n));
        reduce_group<<<blocks,BS>>>(sorted,order,prefix,pri,partial,n);
        finish<<<1,BS>>>(partial,results+dest,blocks);
        TRY(cudaPeekAtLastError());return 0;
    }
    int run(int k,const double* data,int a,int b,int P,int N,double* out,int* ct,U* check){
        TRY(cudaMemset(priority,0,sizeof(U)*n));
        for(int j=0;j<k;++j){
            TRY(cudaMemcpy(x,data+size_t(j)*n,sizeof(double)*n,cudaMemcpyHostToDevice));
            int ret=step(x,xsort,natural_ids,priority,a,b,j);if(ret)return ret;
        }
        reorder<<<blocks,BS>>>(priority,tie,reindexed,n);
        int ret=step(reindexed,priority_sort,tie,nullptr,a,b,5);if(ret)return ret;
        Total m[6];L last;
        TRY(cudaMemcpy(m,results,sizeof(m),cudaMemcpyDeviceToHost));
        TRY(cudaMemcpy(&last,prefix+n-1,sizeof(L),cudaMemcpyDeviceToHost));
        if(int(last>>32)!=P||int(U(last))!=P+N||!P||!N)return 10101;
        for(int j=0;j<7;++j){
            if(j>=k && j<5)continue;
            double ap=j==6?m[5].sa:m[j].ap;
            double loss=j==6?m[5].sl:m[j].loss;
            out[2*j]=100.*ap/P;out[2*j+1]=100.*(1.-loss/P/N);
        }
        ct[0]=m[5].nt;ct[1]=m[5].ng;
        if(check)TRY(cudaMemcpy(check,priority,n*sizeof(U),cudaMemcpyDeviceToHost));
        return 0;
    }
};
extern "C" void* create(int n,int* key,int8_t* y,size_t* used){
    Buffer *b=new Buffer();
    if(b->init(n,key,y)){delete b;return nullptr;}
    *used=b->allocated;return b;
}
extern "C" int run_gpu(void* buf,int k,const double* v,int a,int b,int P,int N,double* out,int* ct,U* check){
    return ((Buffer*)buf)->run(k,v,a,b,P,N,out,ct,check);
}
extern "C" int update_labels(void* buf,int8_t*y){
    Buffer* z=(Buffer*)buf; TRY(cudaMemcpy(z->labels,y,z->n,cudaMemcpyHostToDevice));return 0;
}
extern "C" void destroy(void* buf){delete (Buffer*)buf;}
