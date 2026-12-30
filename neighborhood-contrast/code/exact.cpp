// Exact doubled midranks on all nodes. Evaluate only the eligible projection.
// rows 0..4 are fits, row 5 is fused and tie-grouped, row 6 the archived strict order.
// columns are AP, AUROC in percent. Zeros compare equal. No classifier threshold.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>
#include <numeric>
using namespace std;
namespace {
template<class T> inline void radix(const T* k, int n, int* src, int* tmp, int passes) {
    const int W=2048;
    int count[W];
    for(int pass=0;pass<passes;pass++){
        int shift=pass*11;
        memset(count,0,sizeof(count));
        for(int j=0;j<n;j++) count[(k[j]>>shift)&2047]++;
        int b=0;
        for(int &c:count){int a=c;c=b;b+=a;}
        for(int j=0;j<n;j++){int z=src[j];tmp[count[(k[z]>>shift)&2047]++]=z;}
        swap(src,tmp);
    }
    if(passes%2)memcpy(tmp,src,sizeof(int)*n);
}
struct Stats {
    int P=0,N=0; double loss=0,ap=0;
    void add(int p,int n){
        if(p){
            loss+=double(p)*(N+n*.5);
            ap+=double(p)*(P+p)/(P+N+p+n);
        }
        P+=p;N+=n;
    }
    bool finish(double *out,int wantP,int wantN)const{
        if(P!=wantP || N!=wantN || !P || !N)return false;
        out[0]=100.*ap/P;out[1]=100.*(1.-loss/P/N);
        return true;
    }
};
template<class T> int evaluate(const T* keys,const int* order,const int8_t* y,int n,int a,int b,int wantP,int wantN,
                              uint32_t* pri,double* result,double* strict,int* counts){
    Stats tie,seq;
    int tied=0,groups=0;
    for(int j=n;j>0;){
        int l=j-1;
        T v=keys[order[l]];
        while(l>0 && keys[order[l-1]]==v) --l;
        int p=0,q=0;
        for(int t=j-1;t>=l;--t){
            int z=order[t]; if(pri)pri[z]+=uint32_t(l+j-1);
            if(z==a||z==b||y[z]<0)continue;
            if(y[z]){++p;if(strict)seq.add(1,0);}else{++q;if(strict)seq.add(0,1);}
        }
        tie.add(p,q);
        if(p+q>1)tied+=p+q;
        if(p+q>0)groups++;
        j=l;
    }
    if(!tie.finish(result,wantP,wantN))return 5;
    if(strict && !seq.finish(strict,wantP,wantN))return 6;
    if(counts){counts[0]=tied;counts[1]=groups;}
    return 0;
}
}
extern "C" int assess(int n,int k,const double *v,const int* tieorder,const int8_t* y,
                       int a,int b,int wantP,int wantN,double *res,uint32_t* priority,int *counts){
    if((k!=1&&k!=5)||n<3||a==b||a<0||b<0||a>=n||b>=n||n>100000000)return 1;
    fill(priority,priority+n,0);
    vector<int> ids(n),tmp(n);vector<uint64_t> key(n);
    for(int f=0;f<k;f++,v+=n){
        for(int j=0;j<n;++j){
            double val=v[j];if(!isfinite(val))return 2;
            uint64_t u=0;
            if(val!=0.)memcpy(&u,&val,8);
            key[j]=u ^ ((u>>63)?UINT64_MAX:(uint64_t(1)<<63));
            ids[j]=j;
        }
        radix(key.data(),n,ids.data(),tmp.data(),6);
        int r=evaluate(key.data(),ids.data(),y,n,a,b,wantP,wantN,priority,res+2*f,nullptr,nullptr);
        if(r)return r;
    }
    memcpy(ids.data(),tieorder,n*sizeof(int));
    radix(priority,n,ids.data(),tmp.data(),n*k*2<(1<<22)?2:3);
    return evaluate(priority,ids.data(),y,n,a,b,wantP,wantN,nullptr,res+10,res+12,counts);
}
extern "C" int from_priority(int n,const uint32_t *keys,const int* order,const int8_t* y,int a,int b,
                               int wantP,int wantN,double* dst,double* strict,int* counts){
    return evaluate(keys,order,y,n,a,b,wantP,wantN,nullptr,dst,strict,counts);
}
