#include <mpi.h>
#include <vector>
#include <iostream>
#include <cmath>
#include "shockwave.h" 

int main(int argc, char ** argv){
    MPI_Init(&argc, &argv);
    int rank, size;

    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    int centerx = N / 2;
    int centery = N / 2;

    int rows_per_rank = N / size ;
    int start_row = rank * rows_per_rank;
    int end_row = (rank == size - 1)? N : start_row + rows_per_rank;
    int my_rows = end_row - start_row;

    std::vector<double> local_grid (my_rows * N, 0.0);

    std::vector<int> arrival_times(my_rows * N);
    for(int r = 0; r < my_rows; r++){
        int global_r = start_row + r;
        for(int c = 0; c < N; c++){
            double x = (global_r - centerx + 0.5) * CELL_SIZE;
            double y = (c - centery + 0.5) * CELL_SIZE;
            double dist = std::sqrt(x*x + y*y);
            arrival_times[r * N + c] = (int)(dist / SOUND_SPEED);
        }
    }

    MPI_Barrier(MPI_COMM_WORLD);
    double start_time = MPI_Wtime();

    for (int t = 0; t < TMAX; t++){
        for(int r = 0; r < my_rows; r ++){
            int global_r = start_row + r;
            for (int c = 0; c < N; c++) {
                if (arrival_times[r * N + c] == t){
                    double x = (global_r - centerx + 0.5) * CELL_SIZE;
                    double y = (c - centery + 0.5) * CELL_SIZE;
                    double dist = std::sqrt(x*x + y*y);
                    local_grid[r * N + c] = calPeakPressure(dist);
                }
            }
        }
        MPI_Barrier(MPI_COMM_WORLD);
    }



    std::vector<double> global_grid;
    std::vector<int> counts;
    std::vector<int> displs;

    if (rank == 0){
        global_grid.resize(N * N);
        counts.resize(size);
        displs.resize(size);

        int current_disp = 0;
        for(int i = 0; i < size; i++){
            int r_start = i * rows_per_rank;
            int r_end = (i == size - 1) ? N : r_start + rows_per_rank;
            int r_rows = r_end - r_start;
            
            counts[i] = r_rows * N; 
            displs[i] = current_disp;
            current_disp += counts[i];
        }
    }



    if (rank == 0) global_grid.resize(N * N);

    MPI_Gatherv(
        local_grid.data(), 
        my_rows * N, 
        MPI_DOUBLE,
        global_grid.data(), 
        counts.data(),     
        displs.data(),     
        MPI_DOUBLE,
        0, 
        MPI_COMM_WORLD
    );

    double end_time = MPI_Wtime();
    if (rank == 0) {
        std::cout << "Synchronous MPI Runtime: " << (end_time - start_time) << " seconds." << std::endl;
        std::cout << "Center Pressure: " << global_grid[(N/2)*N + (N/2)] << std::endl;
    }

    MPI_Finalize();
    return 0;
}