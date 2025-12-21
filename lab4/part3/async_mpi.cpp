#include <mpi.h>
#include <vector>
#include <iostream>
#include <cmath>
#include <algorithm>
#include "shockwave.h" 

#define TAG_REQUEST 1
#define TAG_STOP 2
#define TAG_RESULT_HEADER 3
#define TAG_RESULT_DATA 4
#define TAG_MASTER 5

#define CHUNK_SIZE 100

void runMaster(int size, std::vector<double>& global_grid){
    
    int current_row = 0;
    int active_workers = size - 1;
    MPI_Status status;

    int work_info[2];
    
    std::vector<double> recv_buffer;

    while(active_workers > 0){
        int msg_buffer[2];
        MPI_Recv(
            msg_buffer,
            2, 
            MPI_INT,
            MPI_ANY_SOURCE,
            MPI_ANY_TAG,
            MPI_COMM_WORLD,
            &status
        );

        int source = status.MPI_SOURCE;
        int tag = status.MPI_TAG;

        if (tag == TAG_REQUEST){
            if (current_row < N){
                int rows_this_chunk = std::min((int)CHUNK_SIZE, N - current_row);
                work_info[0] = current_row;
                work_info[1] = rows_this_chunk;

                MPI_Send(work_info, 2, MPI_INT, source, TAG_MASTER, MPI_COMM_WORLD);
                
                current_row += rows_this_chunk; 
            }
            else{
                MPI_Send(nullptr, 0, MPI_INT, source, TAG_STOP, MPI_COMM_WORLD);
                active_workers--;
            }
        }
        else if (tag == TAG_RESULT_HEADER){
            int r_start = msg_buffer[0];
            int r_rows  = msg_buffer[1];
            int count = r_rows * N;

            if (recv_buffer.size() < count) recv_buffer.resize(count);
            
            MPI_Recv(recv_buffer.data(), count, MPI_DOUBLE, source, TAG_RESULT_DATA, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
            
            for (int i = 0; i < count; i++) {
                global_grid[(r_start * N) + i] = recv_buffer[i];
            }
        }
    }
}

void runWorker(int rank){
    int centerx = N / 2;
    int centery = N / 2;
    
    std::vector<double> computation_buffer; 
    
    while(true){
        int dummy = 0;
        MPI_Send(&dummy, 1, MPI_INT, 0, TAG_REQUEST, MPI_COMM_WORLD);

        int work_info[2]; 
        MPI_Status status;
        MPI_Recv(
            work_info, 
            2, 
            MPI_INT,
            0,
            MPI_ANY_TAG, 
            MPI_COMM_WORLD,
            &status
        );

        if (status.MPI_TAG == TAG_STOP){
            break; // job is done
        }

        
        int start_row = work_info[0];
        int num_rows = work_info[1];

        computation_buffer.resize(num_rows * N, 0.0);
        
        for(int r = 0; r < num_rows; r++){
            int global_r = start_row + r;
            for(int c = 0; c < N; c++){
                double x = (global_r - centerx + 0.5) * CELL_SIZE;
                double y = (c - centery + 0.5) * CELL_SIZE;
                double dist = std::sqrt(x*x + y*y);

                if ((dist / SOUND_SPEED) <= (double)TMAX) {
                    computation_buffer[r * N + c] = calPeakPressure(dist);
                }
            }
        }

        
        int header[2] = {start_row, num_rows};
        MPI_Send(header, 2, MPI_INT, 0, TAG_RESULT_HEADER, MPI_COMM_WORLD);

        MPI_Send(computation_buffer.data(), num_rows * N, MPI_DOUBLE, 0, TAG_RESULT_DATA, MPI_COMM_WORLD);
    }
    
}


int main(int argc, char ** argv){
    MPI_Init(&argc, &argv);
    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    if (size < 2){
        if (rank == 0) std::cerr << "Error: Async Work Pool requires at least 2 processes (1 Master, 1+ Workers)\n";
        MPI_Finalize();
        return 1;
    }

    std::vector<double> global_grid;
    if (rank == 0) {
        global_grid.resize(N * N, 0.0);
    }

    double start_time = MPI_Wtime();

    if (rank == 0) {
        runMaster(size, global_grid);
    } else {
        runWorker(rank);
    }

    MPI_Barrier(MPI_COMM_WORLD);
    double end_time = MPI_Wtime();

    if (rank == 0) {
        std::cout << "Asynchronous MPI Runtime: " << (end_time - start_time) << " seconds." << std::endl;
        std::cout << "Center Pressure: " << global_grid[(N/2)*N + (N/2)] << std::endl;
    }

    MPI_Finalize();
    return 0;
}