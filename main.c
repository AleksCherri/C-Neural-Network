#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include "mlp.h"

#define D_MODEL    4
#define EXTENDING  1024
#define LEARNING   1000
#define LEARN_RATE 0.001f

#define PRINTING 0 // Prints input and output vectors
#define LOADING  0 // Loads Model from file
#define SAVING   0 // Saving Model to file

#define AFUNC GeLU

#if PRINTING
    #define PRT printf("\n\nInputs:\n");\
    printf("\nParams:\n");\
    for (uint32_t i = 0; i < model->p_c; i++) {\
        printf("%.3f, ", model->params[i]);\
    }\
    for (uint32_t i = 0; i < model->layers[0]; i++) {\
        printf("%.3f, ", inputs[i]);\
    }
#endif

static double ms_between(const struct timespec *start, const struct timespec *end) {
    return (end->tv_sec - start->tv_sec) * 1000.0 +
    (end->tv_nsec - start->tv_nsec) / 1e6;
}

static float MSE(const float *outputs, const float *labels, uint32_t len) {
    float loss = 0;
    for (uint32_t i = 0; i < len; i++) {
        float val = labels[i] - outputs[i];
        loss += val * val;
    }
    return loss / len;
}

void prtout(const Model *model) {
    printf("Outputs:\n");
    for (uint32_t i = model->b_c-model->layers[model->l_c - 1]; i < model->b_c; i++) {
        printf("%.3f ", model->buffer[i]);
    }
    puts("\n");
}

void prtmdl(const Model *model) {
    const float *bias = model->params + model->w_c;
    const float *weights = model->params;

    uint32_t layer = model->layers[0];
    for (uint32_t i = 1; i < model->l_c; i++) {
        uint32_t prev_layer = layer;
        layer = model->layers[i];

        printf("\n\033[4mLAYER %zu\033[0m\n\033[35mWeights\033[0m:\n", i);

        for (uint32_t j = 0; j < layer; j++) {
            for (uint32_t k = 0; k < prev_layer; k++) {
                const float val = weights[k];
                printf("%s%.3f ", (val < 0.0f) ? "" : " ", val);
            }
            printf("\033[32m%zu\033[0m\n", j);
            weights += prev_layer;
        }

        printf("\033[36mBiases\033[0m:\n");
        for (uint32_t j = 0; j < layer; j++) {
            printf("%.3f ", bias[j]);
        }
        puts("");
        bias += layer;
    }
}

int main(void) {
    struct timespec t0, t1;

    float inputs[D_MODEL] = {4,3,2,1};
    float labels[D_MODEL] = {1,2,3,4};

    clock_gettime(CLOCK_MONOTONIC, &t0);
    Model *model;
    if (LOADING) model = loadModel("model.bin");
    else {
        uint16_t layers[] = {D_MODEL, D_MODEL * EXTENDING, D_MODEL};
        //uint16_t layers[] = {4,3,2,1};
        uint32_t layer_count = sizeof(layers) / sizeof(layers[0]);

        model = genModel(layers, layer_count, AFUNC);
    }
    clock_gettime(CLOCK_MONOTONIC, &t1);

    if (!model) {printf("\nNO MODEL!\n"); return 1;}

    printf("\nModel %s: %.3f ms", LOADING ? "load" : "gen", ms_between(&t0, &t1));

    printf("\nLayer count:  %zu", model->l_c);
    printf("\nWeight count: %zu", model->w_c);
    printf("\nBias count:   %zu", model->p_c - model->w_c);
    printf("\nNodes count:  %zu", model->b_c);

    //PRT
    if (PRINTING) {
        puts("\n\nInputs:");
        for (uint32_t i = 0; i < D_MODEL; i++) printf("%.3f ", inputs[i]);
    }

    if (PRINTING) {
        puts("\n\nTarget:");
        for (uint32_t i = 0; i < D_MODEL; i++) printf("%.3f ", labels[i]);
    }

    float *outputs = MLP(model, inputs);
    uint32_t len = model->layers[model->l_c - 1];

    if (PRINTING) prtmdl(model);
    printf("\nMSE before training: %.3f\n", MSE(outputs, labels, len));
    prtout(model);

    clock_gettime(CLOCK_MONOTONIC, &t0);
    for (uint32_t i = 0; i < LEARNING; i++) {
        backProp(model, inputs, labels, LEARN_RATE);
    }
    clock_gettime(CLOCK_MONOTONIC, &t1);

    if (PRINTING) prtmdl(model);

    outputs = MLP(model, inputs);

    printf("\nModel trained: %.3f ms", ms_between(&t0, &t1));
    printf("\nMSE after training: %.3f\n", MSE(outputs, labels, len));
    prtout(model);

    if (SAVING) {
        clock_gettime(CLOCK_MONOTONIC, &t0);
        if (saveModel("model.bin", model) != 0) return EXIT_FAILURE;
        clock_gettime(CLOCK_MONOTONIC, &t1);
        printf("\nModel saved: %.3f ms", ms_between(&t0, &t1));
    }

    clock_gettime(CLOCK_MONOTONIC, &t0);
    freeModel(model);
    clock_gettime(CLOCK_MONOTONIC, &t1);

    printf("Memory release: %.3f ms\n", ms_between(&t0, &t1));

    return 0;
}
