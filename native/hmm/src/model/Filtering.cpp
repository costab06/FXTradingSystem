#include "model/Filtering.h"
#include "model/GaussianEmission.h"
#include "utils.h"
#include <stdexcept>
namespace regime {
static void validate(const HMMParams& p) {
    if (!p.is_valid() || !p.pi.allFinite() || !p.A.allFinite() ||
        !p.mu.allFinite() || !p.sigma.allFinite() ||
        (p.pi.array()<0).any() || (p.A.array()<0).any() ||
        std::abs(p.pi.sum()-1)>1e-9 ||
        (p.A.rowwise().sum().array()-1).abs().maxCoeff()>1e-9)
        throw std::invalid_argument("Invalid HMM parameters");
}
Eigen::MatrixXd filter_states(const HMMParams& p, const Eigen::MatrixXd& x) {
    validate(p);
    if (!x.rows() || x.cols()!=p.n_features || !x.allFinite())
        throw std::invalid_argument("Invalid observations");
    const Eigen::MatrixXd a=p.A.array().log().matrix();
    const Eigen::MatrixXd b=log_emission_matrix(p,x);
    Eigen::MatrixXd out(x.rows(),p.n_states);
    Eigen::RowVectorXd q=p.pi.transpose().array().log().matrix();
    for (Eigen::Index t=0;t<x.rows();++t) {
        if(t) {
            Eigen::MatrixXd joint=a.colwise()+q.transpose();
            q=log_sum_exp_cols(joint);
        }
        q+=b.row(t);
        double z=log_sum_exp(q);
        if(!std::isfinite(z)) throw std::runtime_error("Nonfinite observation likelihood");
        q.array()-=z;
        out.row(t)=q.array().exp().matrix();
    }
    return out;
}
Eigen::RowVectorXd forecast_states(const HMMParams& p,const Eigen::RowVectorXd& posterior,int horizon) {
    validate(p);
    if(horizon<0 || posterior.size()!=p.n_states || !posterior.allFinite() ||
       (posterior.array()<0).any() || std::abs(posterior.sum()-1)>1e-9)
        throw std::invalid_argument("Invalid forecast input");
    Eigen::RowVectorXd q=posterior;
    for(int i=0;i<horizon;++i) q=(q*p.A).eval();
    return q;
}
}
