#ifndef SHOCKWAVE_H
#define SHOCKWAVE_H

#include <cmath>
#include <vector>

const int N = 4000;
const double CELL_SIZE = 10.0;
const double SOUND_SPEED = 343.0;
const double W = 5e9; 
const int TMAX = 100;

double C[9] = {
    2.611369, -1.690128, 0.00805, 0.336743,
    -0.005162, -0.080923, -0.004785, 0.007930, 0.000768
};

double calPeakPressure(double R) {
    if (R < 1.0) R = 1.0;
    double z = R / std::cbrt(W);
    double U = -0.21436 + 1.35034 * std::log10(z);
    double sum = 0.0;
    double Uk = 1.0;
    for (int k = 0; k < 9; k++) {
        sum += C[k] * Uk;
        Uk *= U;
    }
    return std::pow(10.0, sum);
}

#endif