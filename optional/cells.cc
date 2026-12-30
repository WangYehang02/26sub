// Grouped-AP bounds for a clipped dyadic cell of the five-weight simplex.
// First p rows are positives. Inputs are twice zero-based midranks.
#include <algorithm>
#include <array>
#include <cstdint>
#include <vector>
#include <limits>
#include <cassert>

namespace {
using I = int64_t;
constexpr I scale=1000000000000LL;
using V=std::vector<int32_t>;
struct Cell {
    int n,p;
    std::array<V,5> z,low,high;
    V a,d,negative,first,inclusive,strict;
    std::vector<I> dp;
    explicit Cell(int N,int P,const int32_t* ranks):n(N),p(P),a(P),d(P),negative(N-P),
        first(N/8+3),inclusive(P+1),strict(P+1),dp(P+1) {
        for(int k=0;k<5;++k){
            z[k].resize(n);low[k].resize(n);high[k].resize(n);
        }
        for(int i=0;i<n;++i){
            std::array<int,5> row;
            for(int k=0;k<5;++k){
                int v=ranks[5*i+k];
                assert(v>=0 && v<2*n);
                row[k]=z[k][i]=v;
            }
            std::sort(row.begin(),row.end());
            for(int r=1;r<=4;++r){
                low[r][i]=low[r-1][i]+row[r-1];
                high[r][i]=high[r-1][i]+row[5-r];
            }
        }
    }
    // Count negatives at and above each threshold without sorting all negatives.
    // The bucket of 16 rank units is just a search hint; all comparisons are exact.
    void counts(const V &thresholds,int level,bool lower){
        int shift=level+4;
        int cut=0;
        for(int j=0;j<int(first.size());++j){
            while(cut<p && (thresholds[cut]>>shift)<j)++cut;
            first[j]=cut;
        }
        std::fill(inclusive.begin(),inclusive.end(),0);
        std::fill(strict.begin(),strict.end(),0);
        for(int v:negative){
            int b=v>>shift;
            int i=first[b],end=first[b+1];
            if(end-i<=8){
                while(i<end && thresholds[i]<v)++i;
                if(lower)++strict[i];
                while(i<end && thresholds[i]==v)++i;
            }else{
                if(lower){
                    i=std::lower_bound(thresholds.begin()+i,thresholds.begin()+end,v)-thresholds.begin();
                    ++strict[i];
                }
                i=std::upper_bound(thresholds.begin()+i,thresholds.begin()+end,v)-thresholds.begin();
            }
            ++inclusive[i];
        }
        for(int k=p-1;k>=0;--k){
            inclusive[k]+=inclusive[k+1];
            strict[k]+=strict[k+1];
        }
    }
    I lower_bound(){
        I total=0;
        for(int i=0;i<p;){
            int j=i+1;
            int L=a[p-1-i];
            while(j<p && L==a[p-1-j])++j;
            int ge=inclusive[p-i];
            int gt=strict[p-i];
            I best=std::numeric_limits<I>::max(), partial=0;
            for(int t=i;t<=j;++t){
                if(t>i){
                    if(d[p-t]<=L)break;
                    partial+=scale*t/(t+gt);
                }
                best=std::min(best,partial+(j-t)*(scale*j/(j+ge)));
            }
            total+=best;
            i=j;
        }
        return total;
    }
    I upper_bound(){
        dp[0]=0;
        for(int j=1;j<=p;++j){
            int cap=d[p-j];
            int denominator=j+inclusive[p-j+1];
            I c=(scale*j+denominator-1)/denominator;
            I best=0;
            for(int i=j-1;i>=0 && a[p-1-i]<=cap;--i){
                best=std::max(best,dp[i]+(j-i)*c);
            }
            dp[j]=best;
        }
        return dp[p];
    }
    I solve(const int32_t* b,int level,bool lower){
        assert(level>=0 && level<=20);
        int R=(1<<level);
        for(int k=0;k<5;++k){
            assert(b[k]>=0 && b[k]<(1<<level));
            R-=b[k];
        }
        assert(1<=R && R<=4);
        const auto &l=low[R],&h=high[R];
        const auto &z0=z[0],&z1=z[1],&z2=z[2],&z3=z[3],&z4=z[4];
        for(int i=0;i<p;++i){
            int t=b[0]*z0[i]+b[1]*z1[i]+b[2]*z2[i]+b[3]*z3[i]+b[4]*z4[i];
            a[i]=t+l[i];d[i]=t+h[i];
        }
        const auto &e=lower?h:l;
        for(int i=p;i<n;++i)
            negative[i-p]=b[0]*z0[i]+b[1]*z1[i]+b[2]*z2[i]+b[3]*z3[i]+b[4]*z4[i]+e[i];
        std::sort(a.begin(),a.end());
        std::sort(d.begin(),d.end());
        counts(lower?a:d,level,lower);
        return lower?lower_bound():upper_bound();
    }
};
}
extern "C" void* new_cell(int n,int p,const int32_t* raw){
    if(n<2 || n>=100000 || p<1 || p>=n)return nullptr;
    return new Cell(n,p,raw);
}
extern "C" void drop_cell(void* raw){delete static_cast<Cell*>(raw);}
extern "C" int64_t bound_cell(void* raw,const int32_t* b,int level,int lower){
    auto &cell=*static_cast<Cell*>(raw);
    if(level<0||level>20||int64_t(cell.n-1)*2*(1<<level)>INT32_MAX)return -1;
    return cell.solve(b,level,lower!=0);
}
