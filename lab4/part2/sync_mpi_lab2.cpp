#include <mpi.h>
#include <iostream>
#include <vector>
#include <cmath>
#include <fstream>
#include <sstream>
#include <string>
#include <chrono>

int main(int argc, char**argv){
    int rank, size;
    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    const int N = 4000;
    const double D = 1000.0;
    const int ITER = 100;
    const double k = 1e-4;
    const double lambda = 3e-5;
    const double ux = 3.3;
    const double uy = 1.4;
    const double dx = 10.0;
    const double dy = 10.0;
    const double dt = 1;

    std::vector<double> input;

    if (rank == 0){
        input.assign(N*N, 0.0);

        std::ifstream file("./radioactive_matrix.csv");
        if (!file.is_open()) {
            std::cerr << "Error: could not open file\n";
            return 1;
        }
        std::string line;
        for (int i = 0; i < N && std::getline(file, line); ++i) {
            std::stringstream ss(line);
            std::string cell;
            int j = 0;
            while (std::getline(ss, cell, ',') && j < N) {
                input[i * N + j] = std::stod(cell);
                j++;
            }
        }
    }


    std::vector<int> rows_per_rank(size), displacements_rows(size);

    int base = N / size;
    int rem = N % size;

    for (int r = 0; r < size; r++){
        rows_per_rank[r] = base + (r < rem? 1:0);
    }
    displacements_rows[0] = 0;
    for(int r = 1; r < size; r++) displacements_rows[r] = displacements_rows[r-1] + rows_per_rank[r-1];

    std::vector<int> sendcounts(size), displacement_counts(size);
    for (int r = 0; r < size; r++){
        sendcounts[r] = rows_per_rank[r] * N;
        displacement_counts[r] = displacements_rows[r] * N;
    }


    std::vector<double> recvbuf(sendcounts[rank], 0.0);

    MPI_Scatterv(
        (rank==0)? input.data() : nullptr,
        sendcounts.data(),
        displacement_counts.data(),
        MPI_DOUBLE,
        recvbuf.data(),
        sendcounts[rank],
        MPI_DOUBLE,
        0,
        MPI_COMM_WORLD
    );

    int rank_up = (rank == 0)? MPI_PROC_NULL : rank - 1;
    int rank_down = (rank == size-1)? MPI_PROC_NULL : rank + 1;
    
    
    int local_rows = rows_per_rank[rank];
    std::vector<double> local_current((local_rows + 2)* N , 0.0);
    std::vector<double> local_result ((local_rows + 2) * N, 0.0);
    
    for (int i = 0; i < local_rows; i++){
        for (int j = 0; j < N; j++){
            local_current[(i+1) * N + j] = recvbuf[i*N+j];
        }
    }
    
    MPI_Barrier(MPI_COMM_WORLD);
    
    auto start_time = std::chrono::high_resolution_clock::now();

    int running = 1;
    int current_iter = 0;

    
    while(running){
        if (current_iter >= ITER) running = 0;

        MPI_Bcast(&running, 1, MPI_INT, 0, MPI_COMM_WORLD);
        if (!running) break;
        
        MPI_Request reqs[4];
        MPI_Isend(&local_current[1*N], N, MPI_DOUBLE, rank_up, 0, MPI_COMM_WORLD, &reqs[0]);
        MPI_Irecv(&local_current[(local_rows + 1) * N], N, MPI_DOUBLE, rank_down, 0, MPI_COMM_WORLD, &reqs[1]);


        MPI_Isend(&local_current[local_rows * N], N, MPI_DOUBLE, rank_down, 0, MPI_COMM_WORLD, &reqs[2]);
        MPI_Irecv(&local_current[0], N, MPI_DOUBLE, rank_up, 0, MPI_COMM_WORLD, &reqs[3]);
        
        

        
        for(int i = 1; i <= local_rows; i++){
            for (int j = 0; j < N; j++){
                double Cij = local_current[i*N + j];
                
                double Cim1j = (i == 1 && rank == 0) ? 0.0 : local_current[(i - 1) * N + j];
                double Cip1j = (i == local_rows && rank == size - 1) ? 0.0 : local_current[(i + 1) * N + j];
                double Cijm1 = (j == 0) ? 0.0 : local_current[i * N + j - 1];
                double Cijp1 = (j == N - 1) ? 0.0 : local_current[i * N + j + 1];
    
                double adv_x = ux * (Cij - Cim1j) / dx;
                double adv_y = uy * (Cij - Cijm1) / dy;
                
                double term_x = (Cijp1 - 2 * Cij + Cijm1) / (dx * dx);
                double term_y = (Cip1j - 2 * Cij + Cim1j) / (dy * dy);
                double laplace = term_x + term_y;
                
                double DCdt = -adv_x - adv_y + D * laplace - (k + lambda) * Cij;
                local_result[(i + 1) * N + j] = Cij + dt * DCdt;


            }
        }

        MPI_Waitall(4, reqs, MPI_STATUSES_IGNORE);

        
        
        std::swap(local_current, local_result);

        int local_uncontaminated_block_number = 0;
        for (int i = 1; i <= local_rows; i++){
            for (int j = 0; j < N; j++){
                if (local_current[i*N+j] == 0.0){
                    local_uncontaminated_block_number++;
                }
            }
        }

        int global_uncontaminated = 0;
        MPI_Reduce(&local_uncontaminated_block_number, &global_uncontaminated, 1, MPI_INT, MPI_SUM, 0, MPI_COMM_WORLD);
        if (rank == 0 && (iter % 10 == 0))
                std::cout << "Iteration " << iter << " | Uncontaminated cells: "
                        << global_uncontaminated << std::endl;

        MPI_Barrier(MPI_COMM_WORLD);
        current_iter++;
    }

    if (rank == 0){

        auto end_time = std::chrono::high_resolution_clock::now();
        double time_elapse = std::chrono::duration<double>(end_time - start_time).count();
        std::cout << "Total time elapse: " << time_elapse << std::endl;
    }

    std::vector<double> local_result_output(local_rows * N);
    for(int i=0; i < local_rows; i++){
        for (int j = 0; j < N; j++){
            local_result_output[i*N+j] = local_current[(i+1)*N+j];
        }
    }
    
    std::vector<double> output;

    if (rank == 0){
        output.assign(N*N, 0.0);
    }

    MPI_Gatherv(
        local_result_output.data(),
        sendcounts[rank],
        MPI_DOUBLE,
        (rank == 0)? output.data() : nullptr,
        sendcounts.data(),
        displacement_counts.data(),
        MPI_DOUBLE,
        0, 
        MPI_COMM_WORLD
    );


    MPI_Finalize();
    return 0;

}