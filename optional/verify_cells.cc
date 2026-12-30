// Independent check of clipped-simplex certificates. Each coordinate extremum
// is obtained by enumerating binary vertices. AP maximization uses a suffix DP.
// This compilation unit has no dependence on the search implementation.
#include <algorithm>
#include <array>
#include <cstdint>
#include <vector>
#include <cassert>
#include <limits>
using U=uint32_t;
using I=int64_t;
using Values=std::vector<U>;
using Weight=std::array<U,5>;
static constexpr I unit=1000000000000LL;
static U ones(U x) { U v=0;while(x){v+=x&1;x>>=1;}return v; }

struct CheckSide{
    int n,p;
    bool lower;
    std::array<Values,5> z;
    // Maximum/minimum possible increment for positive items, and the single
    // opposing extreme for negatives. Row order here is positives first.
    std::array<Values,4> plus,minus;
    Values low,high,neg,tmp;
    std::vector<I> price,opt;
    std::vector<int> freq;
    CheckSide(int m,int pos,const int64_t* X,bool direction):
      n(m),p(pos),lower(direction),low(p),high(p),neg(n-p),tmp(n),price(p),opt(p+1),freq(1<<14){
        for(int k=0;k<5;++k)z[k].resize(n);
        for(int k=0;k<4;++k){plus[k].resize(n);minus[k].resize(n);}
        for(int i=0;i<n;++i){
            for(int k=0;k<5;++k) {
                assert(X[k*n+i]>=0 && X[k*n+i]<2*n);
                z[k][i]=U(X[k*n+i]);
            }
            U best[4]={0,0,0,0},worst[4]={U(-1),U(-1),U(-1),U(-1)};
            for(U v=1;v<31;++v){
                U r=ones(v)-1;
                U s=0;
                for(int k=0;k<5;++k)if(v>>k&1)s+=z[k][i];
                best[r]=std::max(best[r],s);
                worst[r]=std::min(worst[r],s);
            }
            for(int k=0;k<4;++k){plus[k][i]=best[k];minus[k][i]=worst[k];}
        }
    }
    // Stable integer sort. All scores are below 2*n*D. For a large range
    // use comparison sorting to avoid unnecessary memory.
    void ascending(Values& q,int bits){
        if(q.size()<2400||bits>28){
            std::sort(q.begin(),q.end());
            return;
        }
        int shift=0;
        for(int w:{bits/2,bits-bits/2}){
            int size=1<<w;
            std::fill(freq.begin(),freq.begin()+size,0);
            U* a=shift ? tmp.data():q.data();
            U* b=shift ? q.data():tmp.data();
            for(size_t i=0;i<q.size();++i)++freq[(a[i]>>shift)&(size-1)];
            int offset=0;
            for(int k=0;k<size;++k){
                int f=freq[k];freq[k]=offset;offset+=f;
            }
            for(size_t i=0;i<q.size();++i)b[freq[(a[i]>>shift)&(size-1)]++]=a[i];
            shift+=w;
        }
    }
    I get(const Weight& origin,int depth){
        int D=1<<depth;
        int r=D;
        for(U x:origin)r-=int(x);
        assert(1<=r && r<=4);
        const Values &L=minus[r-1],&H=plus[r-1];
        auto &z0=z[0],&z1=z[1],&z2=z[2],&z3=z[3],&z4=z[4];
        U aa=origin[0],bb=origin[1],cc=origin[2],dd=origin[3],ee=origin[4];
        for(int i=0;i<p;++i){
            U s=aa*z0[i]+bb*z1[i]+cc*z2[i]+dd*z3[i]+ee*z4[i];
            low[i]=s+L[i];high[i]=s+H[i];
        }
        const auto &delta=lower?H:L;
        for(int i=p;i<n;++i)
            neg[i-p]=delta[i]+aa*z0[i]+bb*z1[i]+cc*z2[i]+dd*z3[i]+ee*z4[i];
        int bits=depth;
        while((1LL<<bits)<2LL*n*D)++bits;
        ascending(low,bits);ascending(high,bits);ascending(neg,bits);
        // In ascending order, process positive tie blocks. Every entry of
        // the negative array is consumed at most once.
        int c=0,N=n-p;
        if(lower){
            I ans=0;
            for(int a=0;a<p;){
                U t=low[a];
                int b=a+1;
                while(b<p&&low[b]==t)++b;
                while(c<N&&neg[c]<t)++c;
                I price0=(unit*(p-a))/(p-a+N-c);
                while(c<N&&neg[c]==t)++c;
                I sum=price0*(b-a),best=sum;
                for(int i=b-1;i>=a&&high[i]>t;--i){
                    sum+=unit*(p-i)/(p-i+N-c)-price0;
                    best=std::min(best,sum);
                }
                ans+=best;
                a=b;
            }
            return ans;
        }
        opt[0]=0;
        for(int i=0;i<p;++i){
            while(c<N&&neg[c]<high[i])++c;
            int den=p-i+N-c;
            price[i]=(unit*(p-i)-1)/den+1;
            I m=0;
            for(int j=i;j>=0&&high[j]>=low[i];--j)
                m=std::max(m,opt[j]+(i-j+1)*price[j]);
            opt[i+1]=m;
        }
        return opt[p];
    }
};

struct VerifyTree{
    const uint8_t* rec;
    I size,visited=0,leaves=0,calls=0,slack=INT64_MAX;
    int maxdepth=0;
    CheckSide &A,&B;
    I refA,refB;
    bool walk(Weight b,int level,int need){
        if(level>14||visited>=size||!need)return false;
        maxdepth=std::max(maxdepth,level);
        int keep=rec[visited++];
        if((keep&need)!=keep)return false;
        if((need^keep)&1){
            I margin=A.get(b,level)-refA;
            if(margin<=I(A.p)*100)return false;
            slack=std::min(margin,slack);++calls;
        }
        if((need^keep)&2){
            I margin=refB-B.get(b,level);
            if(margin<=I(B.p)*100)return false;
            slack=std::min(margin,slack);++calls;
        }
        if(!keep){++leaves;return true;}
        if(level==14)return false;
        int kids=0;
        for(int j=0;j<32;++j){
            Weight child;int s=0;
            for(int i=0;i<5;++i){child[i]=2*b[i]+((j>>(4-i))&1);s+=child[i];}
            int next=1<<(level+1);
            // Keep every child containing a point off the two extremal faces.
            if(s<next && s+5>next){
                ++kids;
                if(!walk(child,level+1,keep))return false;
            }
        }
        return kids==6||kids==26;
    }
};
extern "C" void* init_side(int n,int p,const int64_t* rank,int lower){
    if(n>=100000||p<1||p>=n)return nullptr;
    return new CheckSide(n,p,rank,lower!=0);
}
extern "C" void free_side(void* side){delete static_cast<CheckSide*>(side);}
extern "C" I verify_one(void* side,const U* w,int level){
    if(level<0||level>14)return -1;
    Weight b;
    std::copy(w,w+5,b.begin());
    return static_cast<CheckSide*>(side)->get(b,level);
}
extern "C" int verify_tree(void* left,void* right,I refA,I refB,
                             const uint8_t* records,I size,I* stats){
    CheckSide &a=*static_cast<CheckSide*>(left),&b=*static_cast<CheckSide*>(right);
    if(!a.lower||b.lower||a.n!=b.n||a.p!=b.p||size<1)return 0;
    VerifyTree t{records,size,0,0,0,INT64_MAX,0,a,b,refA,refB};
    bool ok=t.walk(Weight{0,0,0,0,0},0,3);
    stats[0]=t.visited;stats[1]=t.leaves;stats[2]=t.maxdepth;stats[3]=t.calls;stats[4]=t.slack;
    return ok&&t.visited==size;
}
