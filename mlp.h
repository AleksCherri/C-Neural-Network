#include <stdint.h>

#ifndef MLP_H
#define MLP_H

typedef enum {
    GeLU = 0,
    ReLU = 1,
    RLU2 = 2,
    Sigm = 3
} ActType;

typedef float (*ActFunc)(float x);

typedef struct {
    uint32_t l_c;     /* Number of layers */
    uint32_t w_c;     /* Number of weights */
    uint32_t p_c;     /* Total number of parameters */
    uint32_t b_c;     /* Number of nodes */
    ActType a_type; /* Index of activation function */
    ActFunc a_func; /* Activation function */
    uint16_t *layers;  /* Layer structure */
    float *params;  /* Parameters weights[w_c] + biases[b_c] */
    float *buffer;  /* Buffer of values post-activation */
    float *zbuffr;  /* Buffer of values pre-activation for backpropagation*/
} Model;

// typedef struct {
//     uint16_t features;
//     uint16_t labels;
//     uint16_t
// } Dataset;

float *MLP(Model *model, const float *inputs);
void   backProp(Model *model, const float *inputs, const float *labels, float learning_rate);
void   freeModel(Model *model);
Model *genModel(const uint16_t *layers, uint32_t layer_count, ActType a_type);
Model *loadModel(const char *filename);
int    saveModel(const char *filename, const Model *model);

#endif
