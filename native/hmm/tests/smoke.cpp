#include "model/ForwardBackward.h"
#include <cmath>
int main() {
 regime::HMMParams p(2,1);
 p.pi << .5,.5;
 p.A << .9,.1,.1,.9;
 p.mu << -1.,1.;
 p.sigma << 1.,1.;
 Eigen::MatrixXd x(3,1); x << -1.,0.,1.;
 auto r=regime::forward_backward(p,x);
 if(!std::isfinite(r.log_likelihood) || !r.gamma.allFinite()) return 1;
 if((r.gamma.rowwise().sum().array()-1.).abs().maxCoeff()>1e-9) return 2;
 return 0;
}
