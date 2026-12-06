#include <cuda_runtime.h>
#include <stdio.h>

__global__ void hellocuda(int n,int *fac){

    int lodu=1;

    for(int i=1;i<=n;i++){
        lodu*=i;
        printf("this is a factorial from thread %d\n",threadIdx.x);
        printf("result is %d\n",lodu);
       
    }
    
    
}

int main(){
    int n=5;
    int *d_fac;
    cudaMalloc(&d_fac,sizeof(int));
    hellocuda<<<1,5>>>(n,d_fac);
    cudaDeviceSynchronize();
    cudaFree(d_fac);
}