// As flicker.c but in d dimensions. l^2 = 4 D tau = 1. Prints info per tracked-person info (I/(N d/2)) and relink probability.
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <stdint.h>
static uint64_t s[2];
static inline uint64_t rotl(uint64_t x,int k){return (x<<k)|(x>>(64-k));}
static inline uint64_t nx(void){uint64_t a=s[0],b=s[1],r=a+b;b^=a;s[0]=rotl(a,24)^b^(b<<16);s[1]=rotl(b,37);return r;}
static inline double U(void){return (nx()>>11)*(1.0/9007199254740992.0);}
static double G(void){double u=U(),v=U();return sqrt(-2*log(u+1e-300))*cos(2*M_PI*v);}
static int d;static double L,*x,*y;
static inline double D2(int i,int j){double t=0;for(int k=0;k<d;k++){double a=x[d*i+k]-y[d*j+k];a-=L*rint(a/L);t+=a*a;}return t;}
int main(int c,char**v){
  d=atoi(v[1]);int N=atoi(v[2]);L=atof(v[3]);int R=atoi(v[4]);double sw=atof(v[5]);int seed=atoi(v[6]);
  s[0]=0x9E3779B97F4A7C15ULL^((uint64_t)seed*1000003);s[1]=0xD1B54A32D192ED03ULL+N*31+d;for(int i=0;i<50;i++)nx();
  x=malloc(8*d*N);y=malloc(8*d*N);int*p=malloc(4*N);double s1=0,s2=0,lk=0;
  double V=pow(L,d);long per=(long)(sw*N*(1+V/pow(3,d/2.0)));
  for(int r=0;r<R;r++){double S=0,m[2];for(int i=0;i<N;i++){for(int k=0;k<d;k++){x[d*i+k]=L*U();y[d*i+k]=x[d*i+k]+sqrt(0.5)*G();}p[i]=i;S+=D2(i,i)-d/2.0;}
    long l=0,ns=0;for(int h=0;h<2;h++)for(int ph=0;ph<2;ph++){long T=ph?per:per/2;double a=0;for(long t=0;t<T;t++){int i=nx()%N,j=nx()%N;
      if(i!=j){double e=D2(i,p[j])+D2(j,p[i])-D2(i,p[i])-D2(j,p[j]);if(e<=0||U()<exp(-e)){int q=p[i];p[i]=p[j];p[j]=q;S+=e;}}
      if(ph){a+=S;if(t%(10*N+1)==0){for(int k=0;k<N;k++)l+=(p[k]==k);ns+=N;}}}if(ph)m[h]=a/T;}
    double q=m[0]*m[1];s1+=q;s2+=q*q;lk+=(double)l/ns;}
  double I=s1/R,se=sqrt((s2/R-I*I)/R),n=N*d/2.0;printf("d=%d N=%4d dens=%6.2f sweeps=%3.0f info/person %.4f +/- %.4f  relink %.4f  ratio %.3f  crowd worth %.2f +/- %.2f\n",d,N,N/V,sw,I/n,se/n,lk/R,I/n/(lk/R),I/(d/2.0),2*se/d);
}
