#include "model/Persistence.h"
#include <sstream>
#include <iomanip>
#include <limits>
#include <locale>
#include <stdexcept>
namespace regime {
void save_model(std::ostream& out,const HMMParams& p){
 if(!p.is_valid()) throw std::invalid_argument("Invalid model");
 std::ostringstream s; s.imbue(std::locale::classic());
 s<<std::setprecision(std::numeric_limits<double>::max_digits10);
 s<<"FINANCIAL_HMM 1 "<<p.n_states<<" "<<p.n_features<<"\n";
 auto write=[&](const auto& m){for(Eigen::Index i=0;i<m.rows();++i){for(Eigen::Index j=0;j<m.cols();++j)s<<m(i,j)<<" ";s<<"\n";}};
 write(p.pi);write(p.A);write(p.mu);write(p.sigma);
 out<<s.str();if(!out)throw std::runtime_error("Model write failed");
}
HMMParams load_model(std::istream& in){
 std::string magic;int version=0,n=0,d=0;
 if(!(in>>magic>>version>>n>>d)||magic!="FINANCIAL_HMM"||version!=1||n<1||d<1||n>1024||d>4096)
   throw std::runtime_error("Invalid model header");
 HMMParams p(n,d);
 auto read=[&](auto& m){for(Eigen::Index i=0;i<m.rows();++i)for(Eigen::Index j=0;j<m.cols();++j)if(!(in>>m(i,j)))throw std::runtime_error("Truncated model");};
 read(p.pi);read(p.A);read(p.mu);read(p.sigma);
 std::string extra;if(in>>extra)throw std::runtime_error("Unexpected model data");
 if(!p.is_valid())throw std::runtime_error("Invalid model parameters");
 return p;
}
}
