#include <mpi.h>
#include <omp.h>
#include <vector>
#include <iostream>
#include <fstream>
#include <sstream>
#include <string>
#include <algorithm>

const int N = 4000;
const int ITER = 100;
const double K[3][3] = {{0.05, 0.1, 0.05}, {0.1, 0.4, 0.1}, {0.05, 0.1, 0.05}};


void compute_row(int i, int local_W, const std::vector<double>& in, std::vector<double>& out) {
    for (int j = 0; j < local_W; j++) {
        double convo_val = 0.0;
        for (int ki = -1; ki <= 1; ki++) {
            for (int kj = -1; kj <= 1; kj++) {
                int ni = i + ki;
                int nj = j + kj;
                double val;
                if (nj < 0 || nj >= local_W) val = 30.0;
                else val = in[ni * local_W + nj];
                convo_val += val * K[ki + 1][kj + 1];
            }
        }
        out[i * local_W + j] = convo_val;
    }
}

void run_simulation(std::vector<double>& local_grid) {
    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    int local_H = N / size;
    std::vector<double> next_grid((local_H + 2) * N, 30.0);

    int up = (rank == 0) ? MPI_PROC_NULL : rank - 1;
    int down = (rank == size - 1) ? MPI_PROC_NULL : rank + 1;

    double t0 = MPI_Wtime();

    for (int it = 0; it < ITER; it++) {
        
        MPI_Request reqs[4];
        MPI_Irecv(&local_grid[0], N, MPI_DOUBLE, up, 0, MPI_COMM_WORLD, &reqs[0]);
        MPI_Irecv(&local_grid[(local_H + 1) * N], N, MPI_DOUBLE, down, 1, MPI_COMM_WORLD, &reqs[1]);
        MPI_Isend(&local_grid[N], N, MPI_DOUBLE, up, 1, MPI_COMM_WORLD, &reqs[2]);
        MPI_Isend(&local_grid[local_H * N], N, MPI_DOUBLE, down, 0, MPI_COMM_WORLD, &reqs[3]);

        
        #pragma omp parallel for
        for (int i = 2; i < local_H; i++) compute_row(i, N, local_grid, next_grid);

        MPI_Waitall(4, reqs, MPI_STATUS_IGNORE);

        if (rank == 0) std::fill(local_grid.begin(), local_grid.begin() + N, 30.0);
        if (rank == size - 1) std::fill(local_grid.end() - N, local_grid.end(), 30.0);

        compute_row(1, N, local_grid, next_grid);
        compute_row(local_H, N, local_grid, next_grid);
        local_grid.swap(next_grid);
        
        
    }

    double t1 = MPI_Wtime();
    if (rank == 0) {
        std::cout << "Synchronous version took second: "<< t1-t0<<std::endl;   
    }
}

int main(int argc, char** argv) {
    int provided;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided);

    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    int local_H = N / size;
    std::vector<double> full_matrix;

    
    if (rank == 0) {
        full_matrix.resize(N * N);
        std::ifstream file("heat_matrix.csv");
        if (!file.is_open()) {
            std::cerr << "Error: could not open file\n";
            MPI_Abort(MPI_COMM_WORLD, 1);
        }
        std::string line;
        for (int i = 0; i < N && std::getline(file, line); ++i) {
            std::stringstream ss(line);
            std::string cell;
            int j = 0;
            while (std::getline(ss, cell, ',') && j < N) {
                full_matrix[i * N + j] = std::stod(cell);
                j++;
            }
        }
        file.close();
        std::cout << "File loaded by Rank 0. Distributing data..." << std::endl;
    }

    std::vector<double> local_data_sync((local_H + 2) * N, 30.0);
    
 
    MPI_Scatter(rank == 0 ? full_matrix.data() : nullptr, local_H * N, MPI_DOUBLE,
                &local_data_sync[N], local_H * N, MPI_DOUBLE, 0, MPI_COMM_WORLD);

    std::vector<double> local_data_async = local_data_sync;


    run_simulation(local_data_sync); 

    MPI_Finalize();
    return 0;
}