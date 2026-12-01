#include "model/Filtering.h"
#include "model/ForwardBackward.h"
#include "model/Viterbi.h"
#include "model/GaussianEmission.h"
#include <cmath>
#include <stdexcept>
#include <iostream>
using namespace regime;
void check(bool ok,const char* msg){if(!ok) throw std::runtime_error(msg);}
double density(double x,double m,double v){return std::exp(-(x-m)*(x-m)/(2*v))/std::sqrt(2*std::acos(-1.)*v);}
int main(){
 HMMParams p(2,1); p.pi<<.6,.4; p.A<<.8,.2,.3,.7; p.mu<<-1.,1.; p.sigma<<.5,2.;
 Eigen::MatrixXd x(3,1); x<<-.8,.2,1.3;
 auto b=log_emission_matrix(p,x);
 for(int t=0;t<3;++t) for(int k=0;k<2;++k)
   check(std::abs(std::exp(b(t,k))-density(x(t,0),p.mu(k,0),p.sigma(k,0)))<1e-12,"Gaussian");
 auto f=filter_states(p,x); auto s=forward_backward(p,x); auto v=viterbi(p,x);
 Eigen::MatrixXd gamma=Eigen::MatrixXd::Zero(3,2);
 double total=0,best=-1; int bestmask=0;
 for(int mask=0;mask<8;++mask){
   int a=mask&1,c=(mask>>1)&1,d=(mask>>2)&1;
   double w=p.pi[a]*std::exp(b(0,a))*p.A(a,c)*std::exp(b(1,c))*p.A(c,d)*std::exp(b(2,d));
   total+=w; gamma(0,a)+=w;gamma(1,c)+=w;gamma(2,d)+=w;
   if(w>best){best=w;bestmask=mask;}
 }
 check(std::abs(s.log_likelihood-std::log(total))<1e-10,"likelihood");
 check((s.gamma-gamma/total).cwiseAbs().maxCoeff()<1e-10,"smoothing");
 check(std::abs(v.log_prob-std::log(best))<1e-10,"Viterbi score");
 for(int t=0;t<3;++t) check(v.states[t]==((bestmask>>t)&1),"Viterbi path");
 for(int n=1;n<=3;++n){
   Eigen::RowVectorXd exact=Eigen::RowVectorXd::Zero(2);
   for(int mask=0;mask<(1<<n);++mask){
     int k=mask&1; double w=p.pi[k]*std::exp(b(0,k));
     for(int t=1;t<n;++t){int j=(mask>>t)&1;w*=p.A(k,j)*std::exp(b(t,j));k=j;}
     exact[k]+=w;
   }
   exact/=exact.sum();
   check((f.row(n-1)-exact).norm()<1e-10,"filter enumeration");
   auto prefix=filter_states(p,x.topRows(n));
   check((prefix-f.topRows(n)).norm()<1e-10,"causality");
 }
 Eigen::RowVectorXd q=f.row(2);
 check((forecast_states(p,q,2)-q*p.A*p.A).norm()<1e-12,"forecast");
 check((forecast_states(p,q,0)-q).norm()<1e-12,"zero horizon");
 p.pi<<1.,0.;p.A.setIdentity();
 check(filter_states(p,x).col(1).isZero(0),"impossible state");
 bool rejected=false;try{filter_states(p,Eigen::MatrixXd(0,1));}catch(const std::invalid_argument&){rejected=true;}
 check(rejected,"empty input");
 rejected=false;try{forecast_states(p,q,-1);}catch(const std::invalid_argument&){rejected=true;}
 check(rejected,"negative horizon");
 HMMParams m(1,2);m.pi<<1.;m.A<<1.;m.mu<<0.,2.;m.sigma<<1.,4.;
 Eigen::VectorXd obs(2);obs<<1.,3.;
 check(std::abs(std::exp(log_emission(m,obs)[0])-density(1,0,1)*density(3,2,4))<1e-12,"multivariate Gaussian");
 std::cout<<"Numerical inference checks passed\n";
}
