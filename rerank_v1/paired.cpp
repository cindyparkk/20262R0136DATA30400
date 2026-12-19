// Aligned sparse dot products + lexical coverage for candidate pairs.
// Inputs are zero-based, sorted scipy CSR matrices with float32 values and int32 indices.
#include <algorithm>
#include <cmath>
#include <cstdint>
extern "C" void pairs(int n, int k, int nf, const int32_t *qrows, const int32_t *docs,
 const int32_t *qp, const int32_t *qi, const float *qv, const int32_t *dp, const int32_t *di,
 const float *dv, const float *props, float *out) {
 #pragma omp parallel for schedule(dynamic,16) num_threads(8)
 for (int r=0;r<n;r++) {
    int a=qrows[r];
    for(int col=0;col<k;col++){
        int pos=r*k+col, b=docs[pos];
        float *dest=out+pos*nf;
        int l=qp[a], u=dp[b], e=qp[a+1], f=dp[b+1];
        float sim=0, qmass=0, dmass=0, maxidf=0, rare=0, idfsum=0;
        int count=0;
        while(l<e && u<f){
            int x=qi[l],y=di[u];
            if(x<y){++l;continue;}
            if(x>y){++u;continue;}
            sim+=qv[l]*dv[u];
            if(nf>1){
                ++count;
                qmass+=qv[l]*qv[l]; dmass+=dv[u]*dv[u];
                auto p=props+5*x;
                maxidf=std::max(maxidf,p[0]);
                idfsum+=p[0];
                rare+=float(p[0]>=6);
                for(int j=1;j<=4;j++) dest[7+j]+=p[j];
            }
            ++l; ++u;
        }
        dest[0]=sim;
        if(nf>1){
            dest[1]=count;dest[2]=qmass;dest[3]=dmass;
            dest[4]=maxidf;dest[5]=rare;dest[6]=idfsum;
            dest[7]=float(count)/std::max(1,f-dp[b]);
        }
    }
 }
}
