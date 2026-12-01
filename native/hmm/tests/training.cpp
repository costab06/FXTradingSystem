#include "model/BaumWelch.h"
#include "model/ForwardBackward.h"
#include "model/Filtering.h"
#include "model/Persistence.h"
#include <random>
#include <sstream>
#include <stdexcept>
#include <cmath>
using namespace regime;
void check(bool ok,const char* msg){if(!ok)throw std::runtime_error(msg);}
int main(){
 std::mt19937 rng(123);std::normal_distribution<double> noise(0,.4);std::uniform_real_distribution<double> u(0,1);
 Eigen::MatrixXd x(600,1);int k=0;
 for(int t=0;t<x.rows();++t){if(u(rng)<.08)k=1-k;x(t,0)=(k?3.:-3.)+noise(rng);}
 auto r=baum_welch_multi_restart(x,2,3,100,1e-6,42);
 check(r.params.is_valid(),"valid trained model");
 check(r.log_likelihoods.size()>1,"training progress");
 for(size_t i=1;i<r.log_likelihoods.size();++i)check(r.log_likelihoods[i]>=r.log_likelihoods[i-1],"monotonic likelihood");
 check(std::abs(r.params.mu(0,0)+3)<.2 && std::abs(r.params.mu(1,0)-3)<.2,"mean recovery");
 check((r.params.A.diagonal().array()>.8).all(),"transition recovery");
 check(std::abs(forward_backward(r.params,x).log_likelihood-r.log_likelihoods.back())<1e-7,"final likelihood");
 std::stringstream ss;save_model(ss,r.params);auto p=load_model(ss);
 check((filter_states(p,x)-filter_states(r.params,x)).norm()<1e-12,"round trip");
 bool bad=false;std::istringstream invalid("FINANCIAL_HMM 2 2 1");try{load_model(invalid);}catch(const std::runtime_error&){bad=true;}check(bad,"version rejection");
 bad=false;std::istringstream truncated("FINANCIAL_HMM 1 2 1 .5");try{load_model(truncated);}catch(const std::runtime_error&){bad=true;}check(bad,"truncation rejection");
 p.pi<<1.,0.;p.A.setIdentity();check(forward_backward(p,x).gamma.col(1).isZero(0),"impossible smoothed state");
 Eigen::MatrixXd flat=Eigen::MatrixXd::Ones(20,1);check(baum_welch(flat,2,10).params.is_valid(),"constant observations");
}
