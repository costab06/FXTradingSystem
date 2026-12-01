#pragma once
#include "HMMParams.h"
#include <iosfwd>
namespace regime {
void save_model(std::ostream& out,const HMMParams& p);
HMMParams load_model(std::istream& in);
}
