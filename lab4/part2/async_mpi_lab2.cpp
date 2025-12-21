#include <mpi.h>
#include <iostream>
#include <vector>
#include <cmath>
#include <fstream>
#include <sstream>
#include <string>
#include <chrono>
#include <algorithm> // for std::max

// Define constants globally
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

// Helper to keep main clean, but logic is sequential
void simulate_sequential(const std::vector<double>& input, std::vector<double>& output) {
    std::vector<double> current = input;
    output = input;
    
    // Pre-calculate constants to save operations inside loop
    double c1 = ux / dx;
    double c2 = uy / dy;
    double c3 = 1.0 / (dx*dx);
    double c4 = 1.0 / (dy*dy);
    double decay = k + lambda;

    for (int iter = 0; iter < ITER; ++iter) {
        for (int i = 0; i < N; ++i) {
            for (int j = 0; j < N; ++j) {
                double Cij = current[i * N + j];
                
                // Boundaries (Physical world boundaries)
                double Cim1j = (i == 0) ? 0.0 : current[(i - 1) * N + j];
                double Cip1j = (i == N - 1) ? 0.0 : current[(i + 1) * N + j];
                double Cijm1 = (j == 0) ? 0.0 : current[i * N + j - 1];
                double Cijp1 = (j == N - 1) ? 0.0 : current[i * N + j + 1];

                double adv_x = c1 * (Cij - Cijm1);
                double adv_y = c2 * (Cij - Cim1j);
                double laplace = (Cijp1 - 2 * Cij + Cijm1) * c3 + (Cip1j - 2 * Cij + Cim1j) * c4;
                
                output[i * N + j] = Cij + dt * (-adv_x - adv_y + D * laplace - decay * Cij);
            }
        }
        std::swap(current, output);
    }
    // Ensure final result is in output
    output = current;
}

int main(int argc, char** argv) {
    int rank, size;
    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    std::vector<double> input;
    if (rank == 0) {
        input.assign(N * N, 0.0);
        std::ifstream file("./radioactive_matrix.csv");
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
                input[i * N + j] = std::stod(cell);
                j++;
            }
        }
    }

    // --- SCATTER SETUP ---
    std::vector<int> rows_per_rank(size);
    int base = N / size;
    int rem = N % size;
    
    // We also need to know the global starting row index for boundary checks
    std::vector<int> global_start_idx(size, 0);

    int current_idx = 0;
    for (int r = 0; r < size; r++) {
        rows_per_rank[r] = base + (r < rem ? 1 : 0);
        global_start_idx[r] = current_idx;
        current_idx += rows_per_rank[r];
    }

    std::vector<int> sendcounts(size), displs(size);
    int disp = 0;
    for (int r = 0; r < size; r++) {
        sendcounts[r] = rows_per_rank[r] * N;
        displs[r] = disp;
        disp += sendcounts[r];
    }

    std::vector<double> recvbuf(sendcounts[rank]);
    MPI_Scatterv(rank == 0 ? input.data() : nullptr, sendcounts.data(), displs.data(),
                 MPI_DOUBLE, recvbuf.data(), sendcounts[rank], MPI_DOUBLE, 0, MPI_COMM_WORLD);

    // --- LOCAL BUFFERS ---
    int local_rows = rows_per_rank[rank];
    int my_global_start = global_start_idx[rank]; // The global row index of my first row

    // Size + 2 for Ghost Rows
    std::vector<double> local_current((local_rows + 2) * N, 0.0);
    std::vector<double> local_result((local_rows + 2) * N, 0.0);

    // Copy received data to center
    for (int i = 0; i < local_rows; i++) {
        std::copy(recvbuf.begin() + i * N, 
                  recvbuf.begin() + (i + 1) * N, 
                  local_current.begin() + (i + 1) * N);
    }

    int rank_up = (rank == 0) ? MPI_PROC_NULL : rank - 1;
    int rank_down = (rank == size - 1) ? MPI_PROC_NULL : rank + 1;

    // Optimization constants
    double c1 = ux / dx;
    double c2 = uy / dy;
    double c3 = 1.0 / (dx*dx);
    double c4 = 1.0 / (dy*dy);
    double decay = k + lambda;

    MPI_Barrier(MPI_COMM_WORLD);
    double start_time = MPI_Wtime();

    int running = 1;
    int iter = 0;

    while (running) {
        if (iter >= ITER) running = 0;
        MPI_Bcast(&running, 1, MPI_INT, 0, MPI_COMM_WORLD);
        if (!running) break;

        // 1. START ASYNC COMMS
        // IMPORTANT: Initialize to MPI_REQUEST_NULL so Waitall ignores unused slots
        MPI_Request reqs[4] = {MPI_REQUEST_NULL, MPI_REQUEST_NULL, MPI_REQUEST_NULL, MPI_REQUEST_NULL};
        
        // Exchange with UP
        MPI_Isend(&local_current[1 * N], N, MPI_DOUBLE, rank_up, 0, MPI_COMM_WORLD, &reqs[0]);
        MPI_Irecv(&local_current[0], N, MPI_DOUBLE, rank_up, 0, MPI_COMM_WORLD, &reqs[1]);

        // Exchange with DOWN
        MPI_Isend(&local_current[local_rows * N], N, MPI_DOUBLE, rank_down, 0, MPI_COMM_WORLD, &reqs[2]);
        MPI_Irecv(&local_current[(local_rows + 1) * N], N, MPI_DOUBLE, rank_down, 0, MPI_COMM_WORLD, &reqs[3]);

        // 2. COMPUTE INNER ROWS (While communication happens in background)
        // Rows 2 to (local_rows-1) do not depend on ghost cells
        for (int i = 2; i <= local_rows - 1; ++i) {
            // Determine global row index to check boundary conditions
            int global_i = my_global_start + (i - 1); 
            
            for (int j = 0; j < N; ++j) {
                double Cij = local_current[i * N + j];

                // Since we are strictly inside the block (i=2..rows-1), Vertical neighbors are safe in local memory
                double Cim1j = local_current[(i - 1) * N + j]; 
                double Cip1j = local_current[(i + 1) * N + j];

                // Horizontal neighbors
                double Cijm1 = (j == 0) ? 0.0 : local_current[i * N + j - 1];
                double Cijp1 = (j == N - 1) ? 0.0 : local_current[i * N + j + 1];

                double adv_x = c1 * (Cij - Cijm1);
                double adv_y = c2 * (Cij - Cim1j);
                double laplace = (Cijp1 - 2 * Cij + Cijm1) * c3 + (Cip1j - 2 * Cij + Cim1j) * c4;

                local_result[i * N + j] = Cij + dt * (-adv_x - adv_y + D * laplace - decay * Cij);
            }
        }

        // 3. WAIT FOR COMMS
        MPI_Waitall(4, reqs, MPI_STATUSES_IGNORE);

        // 4. COMPUTE BOUNDARY ROWS (Rows 1 and local_rows)
        // These depended on the ghost cells we just received
        if (local_rows > 0) {
            std::vector<int> bounds = {1};
            if (local_rows > 1) bounds.push_back(local_rows);

            for (int i : bounds) {
                int global_i = my_global_start + (i - 1);

                for (int j = 0; j < N; ++j) {
                    double Cij = local_current[i * N + j];
                    
                    double Cim1j = (global_i == 0) ? 0.0 : local_current[(i - 1) * N + j];
                    double Cip1j = (global_i == N - 1) ? 0.0 : local_current[(i + 1) * N + j];

                    double Cijm1 = (j == 0) ? 0.0 : local_current[i * N + j - 1];
                    double Cijp1 = (j == N - 1) ? 0.0 : local_current[i * N + j + 1];

                    double adv_x = c1 * (Cij - Cijm1);
                    double adv_y = c2 * (Cij - Cim1j);
                    double laplace = (Cijp1 - 2 * Cij + Cijm1) * c3 + (Cip1j - 2 * Cij + Cim1j) * c4;

                    local_result[i * N + j] = Cij + dt * (-adv_x - adv_y + D * laplace - decay * Cij);
                }
            }
        }

        std::swap(local_current, local_result);

        // 5. REDUCTION
        int local_uncontaminated = 0;
        for (int i = 1; i <= local_rows; ++i) {
            for (int j = 0; j < N; ++j) {
                if (local_current[i * N + j] == 0.0) ++local_uncontaminated;
            }
        }
        int global_uncontaminated = 0;
        MPI_Reduce(&local_uncontaminated, &global_uncontaminated, 1, MPI_INT, MPI_SUM, 0, MPI_COMM_WORLD);
        
        iter++;
    }

    double end_time = MPI_Wtime();
    
    // --- GATHER RESULTS ---
    std::vector<double> send_result(local_rows * N);
    for (int i = 0; i < local_rows; i++) {
        std::copy(local_current.begin() + (i + 1) * N, 
                  local_current.begin() + (i + 2) * N, 
                  send_result.begin() + i * N);
    }

    std::vector<double> output;
    if (rank == 0) output.resize(N * N);

    MPI_Gatherv(send_result.data(), sendcounts[rank], MPI_DOUBLE,
                rank == 0 ? output.data() : nullptr, sendcounts.data(), displs.data(),
                MPI_DOUBLE, 0, MPI_COMM_WORLD);

    if (rank == 0) {
        double parallel_time = end_time - start_time;
        std::cout << "Parallel Time: " << parallel_time << " s\n";

        std::vector<double> seq_out(N*N);
        double t1 = MPI_Wtime();
        simulate_sequential(input, seq_out);
        double t2 = MPI_Wtime();
        std::cout << "Sequential Time: " << (t2-t1) << " s\n";
        std::cout << "Speedup: " << (t2-t1)/parallel_time << "\n";

        double max_diff = 0.0;
        for (int i = 0; i < N * N; ++i) {
            max_diff = std::max(max_diff, std::abs(output[i] - seq_out[i]));
        }
        std::cout << "Max difference (should be ~0): " << max_diff << "\n";
    }

    MPI_Finalize();
    return 0;
}