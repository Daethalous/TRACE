# RECOMBINER: ROBUST AND ENHANCED COMPRESSION WITH BAYESIAN IMPLICIT NEURAL REPRESENTATIONS

Jiajun He˚

University of Cambridge

jh2383@cam.ac.uk

Gergely Flamich˚

University of Cambridge

gf332@cam.ac.uk

Zongyu Guo

University of Science and Technology of China

guozy@mail.ustc.edu.cn

Jose Miguel Hern ´ andez-Lobato ´

University of Cambridge

jmh233@cam.ac.uk

# ABSTRACT

COMpression with Bayesian Implicit NEural Representations (COMBINER) is a recent data compression method that addresses a key inefficiency of previous Implicit Neural Representation (INR)-based approaches: it avoids quantization and enables direct optimization of the rate-distortion performance. However, COMBINER still has significant limitations: 1) it uses factorized priors and posterior approximations that lack flexibility; 2) it cannot effectively adapt to local deviations from global patterns in the data; and 3) its performance can be susceptible to modeling choices and the variational parameters’ initializations. Our proposed method, Robust and Enhanced COMBINER (RECOMBINER), addresses these issues by 1) enriching the variational approximation while retaining a low computational cost via a linear reparameterization of the INR weights, 2) augmenting our INRs with learnable positional encodings that enable them to adapt to local details and 3) splitting high-resolution data into patches to increase robustness and utilizing expressive hierarchical priors to capture dependency across patches. We conduct extensive experiments across several data modalities, showcasing that RECOMBINER achieves competitive results with the best INR-based methods and even outperforms autoencoder-based codecs on lowresolution images at low bitrates. Our PyTorch implementation is available at https://github.com/cambridge-mlg/RECOMBINER/.

# 1 INTRODUCTION

Advances in deep learning recently enabled a new data compression technique impossible with classical approaches: we train a neural network to memorize the data (Stanley, 2007) and then encode the network’s weights instead. These networks are called the implicit neural representation (INR) of the data, and differ from neural networks used elsewhere in three significant ways. First, they treat data as a signal that maps from coordinates to values, such as mapping $( X , Y )$ pixel coordinates to $( R , G , B )$ color triplets in the case of an image. Second, their architecture consists of many fewer layers and units than usual and tends to utilize SIREN activations (Sitzmann et al., 2020). Third, we aim to overfit them to the data as much as possible.

Unfortunately, most INR-based data compression methods cannot directly and jointly optimize ratedistortion, which results in a wasteful allocation of bits leading to suboptimal coding performance. COMpression with Bayesian Implicit NEural Representations (COMBINER; Guo et al., 2023) addresses this issue by picking a variational Gaussian mean-field Bayesian neural network (Blundell et al., 2015) as the INR of the data. This choice enables joint rate-distortion optimization via maximizing the INR’s $\beta$ -evidence lower bound ( $\beta$ -ELBO), where $\beta$ controls the rate-distortion trade-off.

![](images/91f73b5a26059da65b5e5525122aa98cdfc95bdcfc00e24e5c2d92c0d4b0c8bd.jpg)  
Figure 1: Schematic of (a) COMBINER and (b) RECOMBINER, our proposed method. See Sections 2 and 3 for notation. As the INR’s input, RECOMBINER uses $\mathbf { h _ { z } }$ upsampled to pixel-wise positional encodings concatenated with Fourier embeddings. (c) A closer look at how RECOMBINER maps $\mathbf { h _ { z } }$ to the INR input, taking images as an example. FE: Fourier embeddings; FC: fully connected layer.

Finally, the authors encode a weight sample from the INR’s variational weight posterior to represent the data using relative entropy coding (REC; Havasi et al., 2018; Flamich et al., 2020).

Although COMBINER performs strongly among INR-based approaches, it falls short of the stateof-the-art codecs on well-established data modalities both in terms of performance and robustness. In this paper, we identify several issues that lead to this discrepancy: 1) COMBINER employs a fully-factorized Gaussian variational posterior over the INR weights, which tends to underfit the data (Dusenberry et al., 2020), going directly against our goal of overfitting; 2) Overfitting small INRs used by COMBINER is challenging, especially at low bitrates: a small change to any weight can significantly affect the reconstruction at every coordinate, hence optimization by stochastic gradient descent becomes unstable and yields suboptimal results. 3) Overfitting becomes more problematic on high-resolution signals. As highlighted by Guo et al. (2023), the method is sensitive to model choices and the variational parameters’ initialization and requires considerable effort to tune.

We tackle these problems by proposing several non-trivial extensions to COMBINER, which significantly improve the rate-distortion performance and robustness to modeling choices. Hence, we dub our method robust and enhanced COMBINER (RECOMBINER). Concretely, our contributions are:

• We propose a simple yet effective learned reparameterization for neural network weights specifically tailored for INR-based compression, yielding more expressive variational posteriors while matching the computational cost of standard mean-field variational inference.   
• We augment our INR with learnable positional encodings whose parameters only have a local influence on the reconstructed signal, thus allowing deviations from the global patterns captured by the network weights, facilitating overfitting the INR with gradient descent.   
• We split high-resolution data into patches to improve robustness to modeling choices and the variational parameters’ initialization. Moreover, we propose an expressive hierarchical Bayesian model to capture the dependencies across patches to enhance performance.   
• We conduct extensive experiments to verify the effectiveness of our proposed extensions across several data modalities, including image, audio, video and protein structure data. In particular, we show that RECOMBINER achieves better rate-distortion performance than VAE-based approaches on low-resolution images at low bitrates.

# 2 BACKGROUND

This section reviews the essential parts of Guo et al. (2023)’s compression with Bayesian implicit neural representations (COMBINER), as it provides the basis for our method.

Variational Bayesian Implicit Neural Representations: We assume the data we wish to compress can be represented as a continuous function $f : \mathbb { R } ^ { \mathtt { I } } \to \mathbb { R } ^ { 0 }$ from I-dimensional coordinates to ${ \sf 0 }$ - dimensional signal values. Then, our goal is to approximate $f$ with a small neural network $g ( \cdot \mid \mathbf { w } )$

with weights w. Given $L$ hidden layers in the network, we write $\mathbf { w } = [ \mathbf { w } ^ { [ 1 ] } , \dots , \mathbf { w } ^ { [ L ] } ]$ , which represents the concatenation of the $L$ weight matrices $\mathbf { w } ^ { [ 1 ] } , \ldots . \mathbf { w } ^ { [ L ] }$ , each flattened into a rowvector. Guo et al. (2023) propose using variational Bayesian neural networks (BNN; Blundell et al., 2015) that place a prior $p _ { \mathbf { w } }$ and a variational posterior $q _ { \mathbf { w } }$ on the weights. Furthermore, they use Fourier embeddings $\gamma ( \mathbf { x } )$ for the input data (Tancik et al., 2020) and sine activations at the hidden layers (Sitzmann et al., 2020). To infer the implicit neural representation (INR) for some data $\mathcal { D }$ , we treat $\mathcal { D }$ as a dataset of coordinate-value pairs $\left\{ \left( \mathbf { x } _ { i } , \mathbf { y } _ { i } \right) \right\} _ { i = 1 } ^ { D }$ , e.g. for an image, $\mathbf { x } _ { i }$ can be an $( X , Y )$ pixel coordinate and $\mathbf { y } _ { i }$ the corresponding $( R , G , B )$ triplet. Next, we pick a distortion metric $\Delta$ (e.g., mean squared error) and a trade-off parameter $\beta$ to define the $\beta$ -rate-distortion objective:

$$
\mathcal {L} \left(\mathcal {D}, q _ {\mathbf {w}}, p _ {\mathbf {w}}, \beta\right) = \beta \cdot D _ {\mathrm {K L}} \left[ q _ {\mathbf {w}} \| p _ {\mathbf {w}} \right] + \frac {1}{D} \sum_ {i = 1} ^ {D} \mathbb {E} _ {q _ {\mathbf {w}}} \left[ \Delta \left(\mathbf {y} _ {i}, g \left(\mathbf {x} _ {i} \mid \mathbf {w}\right)\right) \right], \tag {1}
$$

where $D _ { \mathrm { K L } } [ q _ { \mathbf { w } } \| p _ { \mathbf { w } } ]$ denotes the Kullback-Leibler divergence of $q _ { \mathbf { w } }$ from $p _ { \mathbf { w } }$ , and as we explain below, it represents the compression rate of a single weight sample w $\sim q _ { \mathbf { w } }$ . Note that Equation (1) corresponds to a negative $\beta$ -evidence lower bound under mild assumptions on $\Delta$ .

We infer the optimal posterior by computing $\begin{array} { r } { q _ { \mathbf { w } } ^ { * } = \arg \operatorname* { m i n } _ { \boldsymbol { q } _ { \mathbf { w } } \in \mathcal { Q } } \mathcal { L } ( \mathcal { D } , q _ { \mathbf { w } } , p _ { \mathbf { w } } , \beta ) } \end{array}$ over an appropriate variational family $\mathcal { Q }$ . Guo et al. (2023) set $\mathcal { Q }$ to be the family of factorized Gaussian distributions.

Training COMBINER: Once we selected a network architecture $g$ for our INRs, a crucial element of COMBINER is to select a good prior on the weights $p _ { \mathbf { w } }$ . Given a training set $\left\{ \mathcal { D } _ { 1 } , \ldots , \mathcal { D } _ { M } \right\}$ and an initial guess for $p _ { \mathbf { w } }$ , Guo et al. (2023) propose the following iterative scheme to select the optimal prior: 1) Fix $p _ { \mathbf { w } }$ and infer the variational INR posteriors $\boldsymbol { q } _ { \mathbf { w } , m } ^ { * }$ for each datum $\mathcal { D } _ { m }$ by minimizng Equation (1); 2) Fix the $q _ { \mathbf { w } , m } ^ { * } \mathbf { s }$ and update the prior parameters $p _ { \mathbf { w } }$ based on the parameters of the posteriors. When the $q _ { \mathbf { w } }$ are Gaussian, Guo et al. (2023) derive analytic formulae for updating the prior parameters. To avoid overloading the notion of training, we refer to learning $p _ { \mathbf { w } }$ and the other model parameters as training, and to learning $q _ { \mathbf { w } }$ as inferring the INR.

Compressing data with COMBINER: Once we picked the INR architecture $g$ and found the optimal prior $p _ { \mathbf { w } }$ , we can use COMBINER to compress new data $\mathcal { D }$ in two steps: 1) We first infer the variational INR posterior $q _ { \mathbf { w } }$ for $\mathcal { D }$ by optimizing Equation (1), after which 2) we encode an approximate sample from $q _ { \mathbf { w } }$ using relative entropy coding (REC), whose expected coding cost is approximately $D _ { \mathrm { K L } } [ q _ { \mathbf { w } } \| p _ { \mathbf { w } } ]$ (Havasi et al., 2018; Flamich et al., 2020). Following Guo et al. (2023), we used depth-limited global-bound $\mathbf { A } ^ { * }$ coding (Flamich et al., 2022), to which we will refer as just $\mathbf { A } ^ { * }$ coding. Unfortunately, applying $\mathbf { A } ^ { * }$ coding to encode a sample from $q _ { \mathbf { w } }$ is infeasible in practice, as the time complexity of the algorithm grows as $\Omega ( \exp ( D _ { \mathrm { K L } } [ \bar { q } _ { \bf w } \| p _ { \bf w } ] ) )$ . Hence, Guo et al. (2023) suggest breaking up the problem into smaller ones. First, they draw a uniformly random permutation $\alpha$ on $\dim ( \mathbf { w } )$ elements, and use it to permute the dimensions of w as $\alpha ( \mathbf { w } ) = \bigl [ \mathbf { w } _ { \alpha ( 1 ) } , \dots , \mathbf { w } _ { \alpha ( \dim ( \mathbf { w } ) ) } \bigr ]$ . Then, they partition $\alpha ( \mathbf { w } )$ into smaller blocks, and compress the blocks sequentially. Permuting the weight vector ensures that the KL divergences are spread approximately evenly across the blocks. As an additional technical note, between compressing each block, we run a few steps of finetuning the posterior of the weights that are yet to be compressed, see Guo et al. (2023) for more details.

# 3 METHODS

In this section, we propose several extensions to Guo et al. (2023)’s framework that significantly improve its robustness and performance: 1) we introduce a linear reparemeterization for the INR’s weights which yields a richer variational posterior family; 2) we augment the INR’s input with learned positional encodings to capture local features in the data and to assist overfitting; 3) we scale our method to high-resolution image compression by dividing the images into patches and introducing an expressive hierarchical Bayesian model over the patch-INRs, and 4) we introduce minor modifications to the training procedure and adaptively select $\beta$ to achieve the desired coding budget. Contributions 1) and 2) are depicted in Figure 1, while 3) is shown in Figure 2.

# 3.1 LINEAR REPARAMETERIZATION FOR THE NETWORK PARAMETERS

A significant limitation of the factorized Gaussian variational posterior used by COMBINER is that it posits dimension-wise independent weights. This assumption is known to be unrealistic (Izmailov et al., 2021) and to underfit the data (Dusenberry et al., 2020), which goes directly against our goal of overfitting the data. On the other hand, using a full-covariance Gaussian posterior approximation would increase the INR’s training and coding time significantly, even for small network architectures.

Hence, we propose a solution that lies in-between: at a high level, we learn a linearly-transformed factorized Gaussian approximation that closely matches the full-covariance Gaussian posterior on average over the training data. Formally, for each layer $l = 1 , \ldots , L$ , we model the weights as $\mathbf { w } ^ { [ l ] } = \mathbf { h } _ { \mathbf { w } } ^ { [ l ] } A ^ { [ l ] }$ , where the $A ^ { [ l ] }$ are square matrices, and we place a factorized Gaussian prior and variational posterior on $\mathbf { h } _ { \mathbf { w } } ^ { [ l ] }$ instead. We learn each $A ^ { [ l ] }$ during the training stage, after which we fix them and only infer factorized posteriors ${ { q } _ { { \bf { h } } _ { \bf { w } } ^ { [ l ] } } }$ when compressing new data. To simplify notation, we collect the $A ^ { [ l ] }$ in a block-diagonal matrix $\pmb { A } = \mathrm { d i a g } ( \pmb { A } ^ { [ 1 ] } , \dots , \pmb { A } ^ { [ L ] } )$ and the $\mathbf { h } _ { \mathbf { w } } ^ { [ l ] }$ in a single row-vector $\mathbf { h } _ { \mathbf { w } } = [ \mathbf { h } _ { \mathbf { w } } ^ { [ 1 ] } , \dots , \mathbf { h } _ { \mathbf { w } } ^ { [ L ] } ]$ , so that now the weights are given by $\mathbf { w } = \mathbf { h } _ { \mathbf { w } } A$ . We found this layer-wise weight reparameterization as efficient as using a joint one for the entire weight vector w. Hence, we use the layer-wise approach, as it is more parameter and compute-efficient.

This simple yet expressive variational approximation has a couple of advantages. First, it provides an expressive full-covariance prior and posterior while requiring much less training and coding time. Specifically, the KL divergence required by Equation (1) is still between factorized Gaussians and we do not need to optimize the full covariance matrices of the posteriors during coding. Second, this parameterization has scale redundancy: for any $c \in \mathbb { R }$ we have $\mathbf { h } _ { \mathbf { w } } A = ( 1 / c \mathbf { \bar { \theta } } \mathbf { \cdot } \mathbf { h } _ { \mathbf { w } } ) ( \bar { c } \cdot A )$ . Hence, if we initialize $\mathbf { h } _ { \mathbf { w } }$ suboptimally during training, $\pmb { A }$ can still learn to compensate for it, making our method more robust. Finally, note that this reparameterization is specifically tailored for INR-based compression and would usually not be feasible in other BNN use-cases, since we learn $\pmb { A }$ while inferring multiple variational posteriors simultaneously.

# 3.2 LEARNED POSITIONAL ENCODINGS

A challenge for overfitting INRs, especially at low bitrates is their global representation of the data, in the sense that each of their weights influences the reconstruction at every coordinate. To mitigate this issue, we extend our INRs to take a learned positional input $\mathbf { z } _ { i }$ at each coordinate $\mathbf { x } _ { i } \colon g \bigl ( \mathbf { x } _ { i } , \bar { \mathbf { z } } _ { i } \mid \mathbf { w } \bigr )$ .

However, it is usually wasteful to introduce a vector for each coordinate in practice. Instead, we use a lower-dimensional row-vector representation $\mathbf { h _ { z } }$ , that we reshape and upsample with a learnable function $\phi$ . In the case of a $W \times H$ image with $F$ -dimensional positional encodings, we could pick $\mathbf { h _ { z } }$ such that $\mathrm { d i m } ( \mathbf { h _ { z } } ) \ll F \cdot W \cdot H$ , then reshape and upsample it to be $F \times W \times H$ by picking $\phi$ to be some small convolutional network. Then, we set ${ \bf z } _ { i } = \phi ( { \bf h } _ { \bf z } ) _ { { \bf x } _ { i } }$ to be the positional encoding at location $\mathbf { x } _ { i }$ . We placed a factorized Gaussian prior and variational posterior on $\mathbf { h _ { z } }$ . Hereafter, we refer to $\mathbf { h _ { z } }$ as the latent positional encodings, $\phi ( \bf { \bar { h } _ { z } } )$ and $\mathbf { z } _ { i }$ as the upsampled positional encodings.

# 3.3 SCALING TO HIGH-RESOLUTION DATA WITH PATCHES

With considerable effort, Guo et al. (2023) successfully scaled COMBINER to high-resolution images by significantly increasing the number of INR parameters. However, they note that the training procedure was very sensitive to hyperparameters, including the initialization of variational parameters and model size selection. Unfortunately, improving the robustness of large INRs using the weight reparameterization we describe in Section 3.1 is also impractical, because the size of the transformation matrix A grows quadratically in the number of weights. Therefore, we split high-resolution data into patches and infer a separate small INR for each patch, in line with other INR-based works as well (Dupont et al., 2022; Schwarz & Teh, 2022; Schwarz et al., 2023). However, the patches’ INRs are independent by default, hence we re-introduce information sharing between the patch-INRs’ weights via a hierarchical model for $\mathbf { h } _ { \mathbf { w } }$ . Finally, we take advantage of the patch structure to parallelize data compression and reduce the encoding time in RECOMBINER, as discussed at the end of this section.

RECOMBINER’s hierarchical Bayesian model: We posit a global representation for the weights $\overline { { \mathbf { h } } } _ { \mathbf { w } }$ , from which each patch-INR can deviate. Thus, assuming that the data $\mathcal { D }$ is split into $P$ patches, for each patch $\pi \in { 1 , \ldots , P }$ , we need to define the conditional distributions of patch representations $\mathbf { h } _ { \mathbf { w } } ^ { ( \pi ) } \mid \overline { { \mathbf { h } } } _ { \mathbf { w } }$ . However, since we wish to model deviations from the global representation, it is natural to decompose the patch representation as $\mathbf { h } _ { \mathbf { w } } ^ { ( \pi ) } = \Delta \mathbf { h } _ { \mathbf { w } } ^ { ( \pi ) } + \overline { { \mathbf { h } } } _ { \mathbf { w } }$ , and specify the conditional distribution of the differences $\Delta \mathbf { h } _ { \mathbf { w } } ^ { ( \pi ) } \mid \overline { { \mathbf { h } } } _ { \mathbf { w } }$ instead, without any loss of generality. In this paper, we place a factorized Gaussian prior and variational posterior on the joint distribution of the global

![](images/3e5cb2a76800afceee583f3767175c0f1941e9e5272722da51e85945f927ce76.jpg)  
(a) Three-level hierarchical model and the corresponding graphical model.

![](images/d1b2592ac9fdd7c88a7b7c4ad0d6a849ea3944c5070520ccd881d497bac8fef9.jpg)  
(b) Permutation.   
Figure 2: Illustration of (a) the three-level hierarchical model and (b) our permutation strategy.

representation and the deviations, given by the following product of $P + 1$ Gaussian measures:

$$
p _ {\overline {{\mathbf {h}}} _ {\mathbf {w}}, \Delta \mathbf {h} _ {\mathbf {w}} ^ {(1: P)}} = \mathcal {N} \left(\bar {\boldsymbol {\mu}} _ {\mathbf {w}}, \operatorname {d i a g} \left(\bar {\boldsymbol {\sigma}} _ {\mathbf {w}}\right)\right) \times \prod_ {\pi = 1} ^ {P} \mathcal {N} \left(\boldsymbol {\mu} _ {\Delta} ^ {(\pi)}, \operatorname {d i a g} \left(\boldsymbol {\sigma} _ {\Delta} ^ {(\pi)}\right)\right) \tag {2}
$$

$$
q _ {\overline {{\mathbf {h}}} _ {\mathbf {w}}, \Delta \mathbf {h} _ {\mathbf {w}} ^ {(1: P)}} = \mathcal {N} (\overline {{\boldsymbol {\nu}}} _ {\mathbf {w}}, \operatorname {d i a g} (\overline {{\boldsymbol {\rho}}} _ {\mathbf {w}})) \times \prod_ {\pi = 1} \mathcal {N} (\boldsymbol {\nu} _ {\Delta} ^ {(\pi)}, \operatorname {d i a g} (\boldsymbol {\rho} _ {\Delta} ^ {(\pi)})), \tag {3}
$$

where $1 : P$ is the slice notation, i.e. $\Delta \mathbf { h } _ { \mathbf { w } } ^ { ( 1 : P ) } \ = \ \Delta \mathbf { h } _ { \mathbf { w } } ^ { ( 1 ) } , \ldots , \Delta \mathbf { h } _ { \mathbf { w } } ^ { ( P ) }$ ∆hp1qw , ∆hpP w Importantly, while the posterior approximation in Equation (3) assumes that the global representation and the differences are independent, $\overline { { \mathbf { h } } } _ { \mathbf { w } }$ and ${ \bf h } _ { \bf w } ^ { ( \pi ) }$ remain correlated. Note that optimizing Equation (1) requires us to compute $D _ { \mathrm { K L } } [ q _ { \mathbf { h } _ { \mathbf { w } } ^ { ( 1 : P ) } } \| p _ { \mathbf { h } _ { \mathbf { w } } ^ { ( 1 : P ) } } ]$ . Unfortunately, due to the complex dependence between the ${ \bf h } _ { { \bf w } } ^ { ( \pi ) } { \bf s } ,$ this calculation is infeasible. Instead, we can minimize an upper bound to it by observing that

$$
\begin{array}{l} D _ {\mathrm {K L}} \left[ q _ {\mathbf {h} _ {\mathbf {w}} ^ {(1: P)}} \| p _ {\mathbf {h} _ {\mathbf {w}} ^ {(1: P)}} \right] \leqslant D _ {\mathrm {K L}} \left[ q _ {\mathbf {h} _ {\mathbf {w}} ^ {(1: P)}} \| p _ {\mathbf {h} _ {\mathbf {w}} ^ {(1: P)}} \right] + D _ {\mathrm {K L}} \left[ q _ {\overline {{\mathbf {h}}} _ {\mathbf {w}} | \mathbf {h} _ {\mathbf {w}} ^ {(1: P)}} \| p _ {\overline {{\mathbf {h}}} _ {\mathbf {w}} | \mathbf {h} _ {\mathbf {w}} ^ {(1: P)}} \right] \\ = D _ {\mathrm {K L}} \left[ q _ {\overline {{\mathbf {h}}} _ {\mathbf {w}}, \mathbf {h} _ {\mathbf {w}} ^ {(1: P)}} \| p _ {\overline {{\mathbf {h}}} _ {\mathbf {w}}, \mathbf {h} _ {\mathbf {w}} ^ {(1: P)}} \right] \\ = D _ {\mathrm {K L}} \left[ q _ {\overline {{\mathbf {h}}} _ {\mathbf {w}}, \Delta \mathbf {h} _ {\mathbf {w}} ^ {(1: P)}} \left\| p _ {\overline {{\mathbf {h}}} _ {\mathbf {w}}, \Delta \mathbf {h} _ {\mathbf {w}} ^ {(1: P)}} \right. \right]. \tag {4} \\ \end{array}
$$

Hence, when training the patch-INRs, we replace the KL term in Equation (1) with the divergence in Equation (4), which is between factorized Gaussian distributions and cheap to compute. Finally, we remark that we can view $\overline { { \mathbf { h } } } _ { \mathbf { w } }$ as side information also prevalent in other neural compression codecs (Balle et al. ´ , 2018), or auxiliary latent variables enabling factorization (Koller & Friedman, 2009).

While Equations (2) and (3) describe a two-level hierarchical model, we can easily extend the hierarchical structure by breaking up patches further into sub-patches and adding extra levels to the probabilistic model. For our experiments on high-resolution audio, images, and video, we found that a three-level hierarchical model worked best, with global weight representation $\overline { { \overline { { \mathbf { h } } } } } _ { \mathbf { w } }$ , second/grouplevel representations $\overline { { \mathbf { h } } } _ { \mathbf { w } } ^ { ( 1 : G ) }$ and third/patch-level representations $\mathbf { h } _ { \mathbf { w } } ^ { ( 1 : P ) }$ , illustrated in Figure 2a. Empirically, a hierarchical model for $\mathbf { h _ { z } }$ did not yield significant gains, thus we only use it for $\mathbf { h } _ { \mathbf { w } }$ .

Compressing high-resolution data with RECOMBINER: An advantage of patching is that we can compress and fine-tune INRs and latent positional encodings of all patches in parallel. Unfortunately, compressing $P$ patches in parallel using COMBINER’s procedure is suboptimal, since the information content between patches might vary significantly. However, by carefully permuting the weights across the patches’ representations we can 1) adaptively allocate bits to each patch to compensate for the differences in their information content and 2) enforce the same coding budget across each parallel thread to ensure consistent coding times. Concretely, we stack representations of each patch in a matrix at each level of the hierarchical model. For example, in our three-level model we set

$$
\boldsymbol {H} _ {\pi ,:} ^ {(0)} = \left[ \mathbf {h} _ {\mathbf {w}} ^ {(\pi)}, \mathbf {h} _ {\mathbf {z}} ^ {(\pi)} \right], \quad \boldsymbol {H} _ {g,:} ^ {(1)} = \overline {{\mathbf {h}}} _ {\mathbf {w}} ^ {(g)}, \quad \boldsymbol {H} ^ {(2)} = \overline {{\overline {{\overline {{\mathbf {h}}}}}}} _ {\mathbf {w}}, \tag {5}
$$

where we use slice notation to denote the ith row as $H _ { i , }$ ,: and the $j$ th column as $H _ { : , j }$ . Furthermore, let $S _ { n }$ denote the set of permutations on $n$ elements. Now, at each level $\ell$ , assume $\pmb { H } ^ { ( \ell ) }$ has $\mathcal { C } _ { \ell }$ columns and $\mathcal { R } _ { \ell }$ rows. We sample a single within-row permutation $\kappa$ uniformly from $S _ { C _ { \ell } }$ and for each column of $\pmb { H } ^ { ( \ell ) }$ we sample an across-rows permutation $\alpha _ { j }$ uniformly from $S _ { \mathcal { R } _ { \ell } }$ elements. Then, we permute $\pmb { H } ^ { ( \ell ) }$ as $\widetilde { \pmb { H } } _ { i , j } ^ { ( \ell ) } = \pmb { H } _ { \alpha _ { j } ( i ) , \kappa ( j ) } ^ { ( \ell ) }$ i,j “ H p ℓ q αj piq,κpjq . Finally, we split the $\pmb { H } ^ { ( \ell ) } \mathbf { s }$ into blocks row-wise, and encode and fine-tune each row in parallel. We illustrate the above procedure in Figure 2b.

# 3.4 EXTENDED TRAINING PROCEDURE

In this section, we describe the ways in which RECOMBINER’s training procedure deviates from COMBINER’s. To begin, we collect the RECOMBINER’s representations into one vector. For nonpatching cases we set $\mathbf { h } = \left[ \mathbf { h } _ { \mathbf { w } } , \mathbf { h } _ { \mathbf { z } } \right]$ , and for the patch case using the three-level hierarchical model we set ${ \bf h } = \mathrm { v e c } ( [ { H ^ { ( 0 ) } , H ^ { ( 1 ) } , H ^ { ( 2 ) } } ] )$ . For simplicity, we denote the factorized Gaussian prior and variational posterior over h as $p _ { \mathbf { h } } \stackrel { \cdot } { = } \mathcal { N } ( \pmb { \mu } , \mathrm { d i a g } ( \pmb { \sigma } ) )$ and $q _ { \mathbf { h } } = \mathcal { N } ( \nu , \mathrm { d i a g } ( \pmb { \rho } ) )$ , where $\pmb { \mu }$ and $\pmb { \nu }$ are the means and $\sigma$ and $\rho$ are the diagonals of covariances of the prior and the posterior, respectively.

Training RECOMBINER: Our objective for the training stage is to obtain the model parameters $A , \phi , \mu , \sigma$ given a training dataset $\left\{ \mathcal { D } _ { 1 } , \ldots , \mathcal { D } _ { M } \right\}$ and a coding budget $C$ . 1 In their work, Guo et al. (2023) control the coding budget implicitly by manually setting different values for $\beta$ in Equation (1). In this paper, we adopt an explicit approach and tune $\beta$ dynamically based on our desired coding budget of $C$ bits. More precisely, after every iteration, we calculate the average KL divergence of the training examples, i.e., $\begin{array} { r } { \bar { \boldsymbol { \delta } } = \frac { 1 } { M } \sum _ { m = 1 } ^ { M } D _ { \mathrm { K L } } [ q _ { \bf h , } \boldsymbol { \it \phi } _ { m } | | p _ { \bf h } ] } \end{array}$ . If $\bar { \delta } > C$ , we update $\beta$ by $\beta  \beta \times ( 1 + \tau _ { C } )$ ; if $\bar { \delta } < C - \epsilon _ { C }$ , we update $\beta$ by $\beta  \beta / ( 1 + \tau _ { C } )$ . Here $\epsilon _ { C }$ is a threshold parameter to stabilize the training process and prevent overly frequent updates to $\beta$ , and $\tau _ { C }$ is the adjustment step size. Unless otherwise stated, we set $\tau _ { C } = 0 . 5$ in our experiments. Empirically, we find the value of $\beta$ stabilizes after 30 to 50 iterations. We present the pseudocode of this prior learning algorithm in Algorithm 1. Then, our training step is a three-step coordinate descent process analogous to Guo et al. (2023)’s:

1. Optimize variational parameters, linear transformation and upsampling network: Fix the prior $p _ { \mathbf { h } }$ , and optimize Equation (1) or its modified version from Section 3.3 via gradient descent. Note, that $\mathcal { L }$ is a function of the linear transform $\pmb { A }$ and upsampling network parameters $\phi$ too:

$$
\left\{\boldsymbol {\nu} _ {m}, \boldsymbol {\rho} _ {m} \right\} _ {m = 1} ^ {M}, \boldsymbol {A}, \phi \leftarrow \underset {\left\{\boldsymbol {\nu} _ {m}, \boldsymbol {\rho} _ {m} \right\} _ {m = 1} ^ {M}, \boldsymbol {A}, \phi} {\arg \min } \left\{\frac {1}{M} \sum_ {m = 1} ^ {M} \mathcal {L} \left(\mathcal {D} _ {m}, q _ {\mathbf {h}, m}, p _ {\mathbf {h}}, \boldsymbol {A}, \phi , \beta\right) \right\}. \tag {6}
$$

2. Update prior: Update the prior parameters by the closed-form solution:

$$
\boldsymbol {\mu} \leftarrow \frac {1}{M} \sum_ {m = 1} ^ {M} \boldsymbol {\nu} _ {m}, \quad \boldsymbol {\sigma} \leftarrow \frac {1}{M} \sum_ {m = 1} ^ {M} \left[ \left(\boldsymbol {\nu} _ {m} - \boldsymbol {\mu}\right) ^ {2} + \boldsymbol {\rho} _ {m} \right]. \tag {7}
$$

3. Update $\beta$ : Set $\beta  \beta \times ( 1 + \tau _ { C } )$ or $\beta  \beta / ( 1 + \tau _ { C } )$ based on the procedure described above.

Note that unlike other INR-based methods (Dupont et al., 2022; Schwarz & Teh, 2022; Schwarz et al., 2023) our training procedure is remarkably stable, as we illustrate in Appendix D.4.

# 4 RELATED WORKS

Nonlinear transform coding: Currently, the dominant paradigm in neural compression is nonlinear transform coding (NTC; Balle et al. ´ , 2020) usually implemented using variational autoencoders (VAE). NTC has achieved impressive performance in terms of both objective metrics (Cheng et al., 2020; He et al., 2022) and perceptual quality (Mentzer et al., 2020), mainly due to their expressive learned non-linear transforms (Balle et al.´ , 2020; Zhu et al., 2021; Liu et al., 2023) and elaborate entropy models (Balle et al. ´ , 2018; Minnen et al., 2018; Guo et al., 2021).

Compressing INRs can also be viewed as a form of NTC: we use gradent descent to transform data into an INR. The idea to quantize INR weights and entropy code them was first proposed by Dupont et al. (2021), whose method has since been extended significantly (Dupont et al., 2022; Schwarz & Teh, 2022; Schwarz et al., 2023). The current state-of-the-art INR-based method, VC-INR (Schwarz et al., 2023), achieves impressive results across several data modalities, albeit at the cost of significantly higher complexity and still falling short of autoencoder-based NTC methods on images. Our method, following COMBINER (Guo et al., 2023), differs from all of the above methods, as it uses REC to encode our variational INRs, instead of quantization and entropy coding.

Linear weight reparameterization: Similar to our proposal in Section 3.1, Oktay et al. (2019) learn an affine reparameterization of the weights of large neural networks. They demonstrate that scalar quantization in the transformed space leads to significant gains in compression performance. However, since they are performing one-shot model compression, their linear transformations have

![](images/d2340873ddf66baa6e66c973af4e9d44198a1505d14168ac372c2fd4ba4bc687.jpg)

![](images/b4d30a93ba294684d40d1a329637edf6b57101e6bc5849db53ca2294ddf67764.jpg)

![](images/89fa1c4f695798d3622c7f035d66e4a437e24dd268b7999f6bd13818086c24e7.jpg)  
(a) RD curve on CIFAR-10 (left) and Kodak (right). We also provide full-resolution plots in Appendix F.

![](images/13a0f96dc7cb85dc4ac26c9b28ddd19f761729fce6b0107f0c4b87d7ce7ea962.jpg)  
(b) RD curve on audio.

![](images/792d8a412c8f10d337d8be59e01ea35de24e4951c7799865366098a17c915bf9.jpg)  
(c) RD curve on video.

![](images/91b2d24e23cf57890f4df6e6396d6f82f89bac54884d9c54236baa58183ec292.jpg)  
(d) RD curve on protein data.

![](images/8b922e24286abe2c17d6d4edea0e1371a9c9c207c254d56b1a928d0f3175e0e0.jpg)  
(e) Decoded videos and residuals.

![](images/710fcb94db2e17f81a18147e289594341d01e68bbc1d61adda38c38447ccc106.jpg)  
(f) Decoded protein structure examples.   
Figure 3: Quantitive evaluation and qualitative examples of RECOMBINER on image, audio, video, and 3D protein structure. Kbps stands for kilobits per second, RMSD stands for Root Mean Square Deviation, and bpa stands for bits per atom. For all plots, we use solid lines to denote INR-based codecs, dotted lines to denote VAE-based codecs, and dashed lines to denote classical codecs.

very few parameters as they need to transmit them alongside the quantized weights, limiting their expressivity. On the other hand, RECOMBINER learns the linear transform during training after which it is fixed and shared between communicating parties, thus it does not cause any communication overhead. Therefore, our linear transformation can be significantly more expressive.

Positional encodings: Some recent works have demonstrated that learning positional features is beneficial for fitting INRs (Jiang et al., 2020; Kim et al., 2022; Muller et al. ¨ , 2022; Ladune et al., 2023). Sharing a similar motivation, our method essentially incorporates implicit representations with explicit ones, forming a hybrid INR framework (Chen et al., 2023).

# 5 EXPERIMENTAL RESULTS

In this section, we evaluate RECOMBINER on image, audio, video, and 3D protein structure data and demonstrate that it achieves strong performance across all modalities. We also perform extensive ablation studies on the CIFAR-10 and Kodak datasets which demonstrate RECOMBINER’s robustness and the effectiveness of each of our proposed solutions. For all experiments, we use a 4-layer, 32- hidden unit SIREN network (Sitzmann et al., 2020) as the INR architecture unless otherwise stated, and a small 3-layer convolution network as the upsampling network $\phi$ , as shown in Figure 6 in the appendix. See Appendix C for the detailed description of our experimental setup.

![](images/e56a9e1f814b31136f463845bcb7eb4db76439eb54b4f65c8808352bd199027c.jpg)  
(a) w/o positional encodings; bitrate 0.287 bpp; PSNR 25.62 dB.

![](images/da3e13b8cf8f304edda0a51a742aba0cb6ff8e78ffcbef936a501bcd57a92a61.jpg)  
(b) with positional encodings; bitrate 0.316 bpp; PSNR 26.85 dB.

![](images/f5ac19d327e16a67edd44a9898130958e9fdae0d33bab8c449aec45f80eeeb60.jpg)  
(c) with positional encodings; bitrate 0.178 bpp; PSNR 25.05 dB.   
Figure 4: Comparison between kodim24 details compressed with and without learnable positional encodings. (a)(b) have similar bitrates and (a)(c) have similar PSNRs.

# 5.1 DATA COMPRESSION ACROSS MODALITIES

Image: We evaluate RECOMBINER on the CIFAR-10 (Krizhevsky et al., 2009) and Kodak (Kodak, 1993) image datasets, and show its rate-distortion (RD) performance in Figure 3a, and compare it against recent INR and VAE-based methods, as well as VTM (JVET, 2020)2, BPG (Bellard, 2014) and JPEG2000. RECOMBINER displays remarkable performance on CIFAR-10, especially at low bitrates, outperforming even VAE-based codecs. On Kodak, it outperforms most INR-based codecs and is competitive with the more complex VC-INR method of Schwarz et al. (2023). Finally, while RECOMBINER still falls behind VAE-based codecs, it significantly reduces the performance gap.

Audio: Following the experimental set-up of Guo et al. (2023), we evaluate our method on the LibriSpeech (Panayotov et al., 2015) dataset. In Figure 3b, we depict RECOMBINER’s RD curve on the full test set, alongside the curves of VC-INR, $\mathrm { C O I N + + }$ , and MP3. We can see RECOMBINER outperforms both $\mathrm { C O I N + + }$ and MP3 and matches with VC-INR. Since Guo et al. (2023) only tested COMBINER on 24 test clips, we do not include COMBINER in this plot but put an extra comparison in Figure 13 in Appendix F, where we can also see that RECOMBINER clearly outperforms COMBINER.

Video: We evaluate RECOMBINER on UCF-101 action recognition dataset (Soomro et al., 2012), following Schwarz et al. (2023)’s experimental setup. However, as they do not report their traintest split and due to the time-consuming encoding process of our approach, we only benchmark our method against H.264 and H.265 on 16 randomly selected video clips. Figure 3c shows RECOM-BINER achieves comparable performance to the classic domain-specific codecs H.264 and H.265, especially at lower bitrates. However, there is still a gap between our approach and H.264 and H.265 when they are configured to prioritize quality. Figure 3e shows a non-cherry-picked video compressed with RECOMBINER at two different bitrates and its reconstruction errors.

3D Protein Structure: To further illustrate the applicability of our approach, we use it to compress the 3D coordinates of $\mathbf { \boldsymbol { C } } \alpha$ atoms in protein fragments. We take domain-specific lossy codecs as baselines, including Foldcomp (Kim et al., 2023), PDC (Zhang & Pyle, 2023) and PIC (Staniscia & Yu, 2023). Surprisingly, as shown in Figure 3d, RECOMBINER’s performance is competitive with highly domain-specific codecs. Furthermore, it allows us to tune its rate-distortion performance, whereas the baselines only support a certain compression rate. Since the experimental resolution of 3D structures is typically between $1 { - } 3 \mathrm { \AA }$ ( RCSB Protein Data Bank, 2000), RECOMBINER could help with reducing the increasing storage demand for protein structures without losing key information. Figure 3f shows non-cherry-picked examples compressed with our method.

# 5.2 EFFECTIVENESS OF OUR SOLUTIONS, ABLATION STUDIES AND RUNTIME ANALYSIS

This section showcases RECOMBINER’s robustness to model size and the effectiveness of each component. Appendix D.1 provides additional visualizations for a deeper understanding of our methods.

Positional encodings facilitate local deviations: Figure 4 compares images obtained by RECOM-BINER with and without positional encodings at matching bitrates and PSNRs. As we can see, positional encodings preserve intricate details in fine-textured regions while preventing noisy artifacts in other regions of the patches, making RECOMBINER’s reconstructions more visually pleasing.

![](images/f617942f2784ac3c3f382c7bf3af15e51f60cb79f052ca44fb3c4de31f885ba9.jpg)  
(a) Robustness to model size

![](images/91d16a69ebd9daf893c3f1e8c5517cd1195b7bfdf74a80ddfaa7dc410176a803.jpg)  
(b) Ablation study on CIFAR-10.

![](images/626b5009b438489cfb2b1ebe4d62aa35306aba4b975a000cc262ee1829846042.jpg)  
(c) Ablation study on Kodak.   
Figure 5: (a) RD performances of COMBINER and RECOMBINER with different numbers of hidden units. (b)(c) Ablation studies on CIFAR-10 and Kodak. LR: linear reparameterization; PE: positional encodings; HM: hierarchical model; RP: random permutation across patches. We describe the details of experimental settings for ablation studies in Appendix C.3.

RECOMBINER is more robust to model size: Using the same INR architecture, Figure 5a shows COMBINER and RECOMBINER’s RD curves as we vary the number of hidden units. RECOMBINER displays minimal performance variation and also consistently outperforms COMBINER. Based on Figure 7 in Appendix D, this phenomenon is likely due to RECOMBINER’s linear weight reparameterization allowing it to more flexibly prune its weight representations.

Ablation study: In Figures 5b and 5c, we ablate our linear reparameterization, positional encodings, hierarchical model, and permutation strategy on CIFAR-10 and Kodak, with five key takeaways:

1. Linear weight reparameterization consistently improves performance on both datasets, yielding up to 4dB gain on CIFAR-10 at high bitrates and over 0.5 dB gain on Kodak in PSNR.   
2. Learnable positional encodings provide more substantial advantages at lower bitrates. On CIFAR-10, the encodings contribute up to 0.5 dB gain when the bitrate falls below 2 bpp. On Kodak, the encodings provide noteworthy gains of 2 dB at low bitrates and 1 dB at high bitrates.   
3. Surprisingly, the hierarchical model without positional encodings can degrade performance. We hypothesize that this is because directly applying the hierarchical model poses challenges in optimizing Equation (1). A potential solution is to warm up the rate penalty $\beta$ level by level akin to what is done in hierarchical VAEs (Sønderby et al., 2016), which we leave for further work.   
4. However, positional encodings appear to consistently alleviate this optimization difficulty, yielding 0.5 dB gain when used with hierarchical models.   
5. Our proposed permutation strategy provides significant gains of 0.5 dB at low bitrates and more than 1.5 dB at higher bitrates.

Runtime Analysis: We list RECOMBINER’s encoding and decoding times in Appendix D.5. Unfortunately, our approach exhibits a long encoding time, similar to COMBINER. However, our decoding process is still remarkably fast, matching the speed of COIN and COMBINER, even on CPUs.

# 6 CONCLUSIONS AND LIMITATIONS

In this paper, we propose RECOMBINER, a new codec based on several non-trivial extensions to COMBINER, encompassing the linear reparameterization for the network weights, learnable positional encodings, and expressive hierarchical Bayesian models for high-resolution signals. Experiments demonstrate that our proposed method sets a new state-of-the-art on low-resolution images at low bitrates, and consistently delivers strong results across other data modalities.

A major limitation of our work is the encoding time complexity and tackling it should be of primary concern in future work. A possible avenue for solving this issue is to reduce the number of parameters to optimize over and switch from inference over weights to modulations using, e.g. FiLM layers (Perez et al., 2018), as is done in other INR-based works. A second limitation is that while compressing with patches enables parallelization and higher robustness, it is suboptimal as it leads to block artifacts, as can be seen in Figure 4. Third, as Guo et al. (2023) demonstrate, the approximate samples given by $\mathbf { A } ^ { * }$ coding significantly impact the methods performance, e.g. by requiring more fine-tuning. An interesting question is whether an exact REC algorithm could be adapted to solve this issue, such as the recently developed greedy Poisson rejection sampler (Flamich, 2023).

# 7 ACKNOWLEDGEMENTS

The authors would like to thank Runsen Feng for helping us ensure that our baseline for our experiments on video compression is correctly set up. GF acknowledges funding from DeepMind. ZG acknowledges funding from the Outstanding PhD Student Program at the University of Science and Technology of China.

# REFERENCES

Eirikur Agustsson and Radu Timofte. Ntire 2017 challenge on single image super-resolution: Dataset and study. In Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition (CVPR) Workshops, 2017.   
Johannes Balle, Philip A Chou, David Minnen, Saurabh Singh, Nick Johnston, Eirikur Agustsson, ´ Sung Jin Hwang, and George Toderici. Nonlinear transform coding. IEEE Journal of Selected Topics in Signal Processing, 2020.   
Johannes Balle, David Minnen, Saurabh Singh, Sung Jin Hwang, and Nick Johnston. Variational ´ image compression with a scale hyperprior. In International Conference on Learning Representations, 2018.   
Fabrice Bellard. BPG image format. https://bellard.org/bpg/, 2014. Accessed: 2023- 09-27.   
Charles Blundell, Julien Cornebise, Koray Kavukcuoglu, and Daan Wierstra. Weight uncertainty in neural network. In International Conference on Machine Learning, 2015.   
Hao Chen, Matthew Gwilliam, Ser-Nam Lim, and Abhinav Shrivastava. Hnerf: A hybrid neural representation for videos. In Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition, 2023.   
Zhengxue Cheng, Heming Sun, Masaru Takeuchi, and Jiro Katto. Learned image compression with discretized gaussian mixture likelihoods and attention modules. In Proceedings of the IEEE/CVF conference on computer vision and pattern recognition, 2020.   
Emilien Dupont, Adam Golinski, Milad Alizadeh, Yee Whye Teh, and Arnaud Doucet. Coin: Compression with implicit neural representations. In Neural Compression: From Information Theory to Applications–Workshop@ ICLR 2021, 2021.   
Emilien Dupont, Hrushikesh Loya, Milad Alizadeh, Adam Golinski, Y Whye Teh, and Arnaud Doucet. Coin $^ { + + }$ : Neural compression across modalities. Transactions on Machine Learning Research, 2022.   
Michael Dusenberry, Ghassen Jerfel, Yeming Wen, Yian Ma, Jasper Snoek, Katherine Heller, Balaji Lakshminarayanan, and Dustin Tran. Efficient and scalable bayesian neural nets with rank-1 factors. In International conference on machine learning, 2020.   
Chelsea Finn, Pieter Abbeel, and Sergey Levine. Model-agnostic meta-learning for fast adaptation of deep networks. In International conference on machine learning, 2017.   
Gergely Flamich. Greedy Poisson rejection sampling. In Advances in Neural Information Processing Systems, 2023.   
Gergely Flamich, Marton Havasi, and Jose Miguel Hern ´ andez-Lobato. Compressing images by ´ encoding their latent representations with relative entropy coding. In Advances in Neural Information Processing Systems, 2020.   
Gergely Flamich, Stratis Markou, and Jose Miguel Hern ´ andez-Lobato. Fast relative entropy coding ´ with $\mathbf { A } ^ { * }$ coding. In International Conference on Machine Learning, 2022.   
Zongyu Guo, Zhizheng Zhang, Runsen Feng, and Zhibo Chen. Causal contextual prediction for learned image compression. IEEE Transactions on Circuits and Systems for Video Technology, 2021.

Zongyu Guo, Gergely Flamich, Jiajun He, Zhibo Chen, and Jose Miguel Hern ´ andez-Lobato. Com-´ pression with Bayesian implicit neural representations. In Advances in Neural Information Processing Systems, 2023.   
Marton Havasi, Robert Peharz, and Jose Miguel Hern ´ andez-Lobato. Minimal random code learning: ´ Getting bits back from compressed model parameters. In International Conference on Learning Representations, 2018.   
Dailan He, Ziming Yang, Weikun Peng, Rui Ma, Hongwei Qin, and Yan Wang. Elic: Efficient learned image compression with unevenly grouped space-channel contextual adaptive coding. In Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition, 2022.   
Edward J Hu, Phillip Wallis, Zeyuan Allen-Zhu, Yuanzhi Li, Shean Wang, Lu Wang, Weizhu Chen, et al. Lora: Low-rank adaptation of large language models. In International Conference on Learning Representations, 2021.   
Pavel Izmailov, Sharad Vikram, Matthew D Hoffman, and Andrew Gordon Gordon Wilson. What are Bayesian neural network posteriors really like? In International conference on machine learning, 2021.   
Chiyu Jiang, Avneesh Sud, Ameesh Makadia, Jingwei Huang, Matthias Nießner, Thomas Funkhouser, et al. Local implicit grid representations for 3d scenes. In Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition, 2020.   
JVET. VVC offical test model. https://jvet.hhi.fraunhofer.de, 2020. Accessed: 2024-03-05.   
Hyunbin Kim, Milot Mirdita, and Martin Steinegger. Foldcomp: a library and format for compressing and indexing large protein structure sets. Bioinformatics, 2023.   
Subin Kim, Sihyun Yu, Jaeho Lee, and Jinwoo Shin. Scalable neural video representations with learnable positional features. In Advances in Neural Information Processing Systems, 2022.   
Durk P Kingma, Tim Salimans, and Max Welling. Variational dropout and the local reparameterization trick. In Advances in Neural Information Processing Systems, 2015.   
Eastman Kodak. Kodak Lossless True Color Image Suite (PhotoCD PCD0992). http://r0k. us/graphics/kodak/, 1993.   
Daphne Koller and Nir Friedman. Probabilistic graphical models: principles and techniques. MIT press, 2009.   
Alex Krizhevsky, Geoffrey Hinton, et al. Learning multiple layers of features from tiny images, 2009.   
Theo Ladune, Pierrick Philippe, F ´ elix Henry, Gordon Clare, and Thomas Leguay. Cool-chic: ´ Coordinate-based low complexity hierarchical image codec. In Proceedings of the IEEE/CVF International Conference on Computer Vision, 2023.   
Jinming Liu, Heming Sun, and Jiro Katto. Learned image compression with mixed transformercnn architectures. In Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition, 2023.   
Fabian Mentzer, George D Toderici, Michael Tschannen, and Eirikur Agustsson. High-fidelity generative image compression. In Advances in Neural Information Processing Systems, 2020.   
David Minnen, Johannes Balle, and George D Toderici. Joint autoregressive and hierarchical priors ´ for learned image compression. In Advances in neural information processing systems, 2018.   
Thomas Muller, Alex Evans, Christoph Schied, and Alexander Keller. Instant neural graphics prim-¨ itives with a multiresolution hash encoding. ACM Transactions on Graphics, 2022.   
Deniz Oktay, Johannes Balle, Saurabh Singh, and Abhinav Shrivastava. Scalable model compression´ by entropy penalized reparameterization. In International Conference on Learning Representations, 2019.

Vassil Panayotov, Guoguo Chen, Daniel Povey, and Sanjeev Khudanpur. Librispeech: An asr corpus based on public domain audio books. In 2015 IEEE International Conference on Acoustics, Speech and Signal Processing (ICASSP), 2015.   
Ethan Perez, Florian Strub, Harm De Vries, Vincent Dumoulin, and Aaron Courville. Film: Visual reasoning with a general conditioning layer. In AAAI conference on artificial intelligence, 2018.   
RCSB Protein Data Bank. PDB Statistics: PDB data distribution by resolution. https://www. rcsb.org/stats/distribution-resolution, 2000. Accessed: 2023-09-27.   
Jonathan Richard Schwarz and Yee Whye Teh. Meta-learning sparse compression networks. Transactions on Machine Learning Research, 2022.   
Jonathan Richard Schwarz, Jihoon Tack, Yee Whye Teh, Jaeho Lee, and Jinwoo Shin. Modalityagnostic variational compression of implicit neural representations. In International conference on machine learning, 2023.   
Vincent Sitzmann, Julien N. P. Martel, Alexander W. Bergman, David B. Lindell, and Gordon Wetzstein. Implicit neural representations with periodic activation functions. In Advances in Neural Information Processing Systems, 2020.   
Casper Kaae Sønderby, Tapani Raiko, Lars Maaløe, Søren Kaae Sønderby, and Ole Winther. Ladder variational autoencoders. In Advances in neural information processing systems, 2016.   
Khurram Soomro, Amir Roshan Zamir, and Mubarak Shah. UCF101: A dataset of 101 human actions classes from videos in the wild. arXiv preprint arXiv:1212.0402, 2012.   
Luke Staniscia and Yun William Yu. Image-centric compression of protein structures improves space savings. BMC Bioinformatics, 2023.   
Kenneth O Stanley. Compositional pattern producing networks: A novel abstraction of development. Genetic programming and evolvable machines, 2007.   
Matthew Tancik, Pratul Srinivasan, Ben Mildenhall, Sara Fridovich-Keil, Nithin Raghavan, Utkarsh Singhal, Ravi Ramamoorthi, Jonathan Barron, and Ren Ng. Fourier features let networks learn high frequency functions in low dimensional domains. In Advances in Neural Information Processing Systems, 2020.   
Suramya Tomar. Converting video formats with FFmpeg. Linux Journal, 2006.   
Brian Trippe and Richard Turner. Overpruning in variational Bayesian neural networks. In Advances in Approximate Bayesian Inference workshop at NIPS 2017, 2017.   
Chengxin Zhang and Anna Marie Pyle. PDC: a highly compact file format to store protein 3D coordinates. Database (Oxford), 2023.   
Yinhao Zhu, Yang Yang, and Taco Cohen. Transformer-based transform coding. In International Conference on Learning Representations, 2021.

# A NOTATIONS

We summarize the notations used in this paper in Table 1:

Table 1: Notations.   

<table><tr><td>Notation</td><td>Name</td></tr><tr><td>β</td><td>rate penalty hyperparameter in Equation (1)</td></tr><tr><td>C</td><td>coding budget</td></tr><tr><td>τC</td><td>step size for adjusting β</td></tr><tr><td>εC</td><td>threshold parameter to stabilize training when adjusting β</td></tr><tr><td>w</td><td>weights in INR</td></tr><tr><td>xi</td><td>ith coordinate</td></tr><tr><td>yi</td><td>ith signal value</td></tr><tr><td>zi</td><td>RECOMBINER&#x27;s upsampled positional encodings at coordinate xi</td></tr><tr><td>hw</td><td>RECOMBINER&#x27;s latent INR weights</td></tr><tr><td>hz</td><td>RECOMBINER&#x27;s latent positional encodings</td></tr><tr><td>hw(π)</td><td>latent INR weights for πth patch (lowest level of the hierarchical model)</td></tr><tr><td>hz(π)</td><td>latent positional encodings for πth patch (lowest level of the hierarchical model)</td></tr><tr><td>hww(g)</td><td>gth representation in the second level of the hierarchical model</td></tr><tr><td>hww</td><td>third level representations of the hierarchical model</td></tr><tr><td>ν</td><td>mean of the Gaussian posterior</td></tr><tr><td>μ</td><td>mean of the Gaussian prior</td></tr><tr><td>ρ</td><td>diagonal of the covariance matrix of the Gaussian posterior</td></tr><tr><td>σ</td><td>diagonal of the covariance matrix of the Gaussian prior</td></tr><tr><td>A</td><td>RECOMBINER&#x27;s linear transform on INR weights</td></tr><tr><td>H(ℓ)</td><td>matrix stacking representations in the ℓth level defined in Equation (5)</td></tr><tr><td>H(ℓ)</td><td>matrix for representations in the ℓth level after permutation</td></tr><tr><td>D</td><td>a signal data point (as a dataset with coordinate-value pairs)</td></tr><tr><td>Sn</td><td>set of all permutations on n elements</td></tr><tr><td>γ(·)</td><td>Fourier embedding to coordinates</td></tr><tr><td>α(·), κ(·)</td><td>a permutation</td></tr><tr><td>φ(·)</td><td>upsampling network for positional encodings</td></tr><tr><td>g(·|w)</td><td>INR with weights w</td></tr></table>

# B RECOMBINER’S TRAINING ALGORITHMS

We describe the algorithm to train RECOMBINER in Algorithm 1.

Algorithm 1 Training RECOMBINER: the prior, the linear transform A and upsampling network ϕ   
Require: Training data $\{\mathcal{D}_1,\dots,\mathcal{D}_M\}$ ; desired bitrate $C$ . Initialize: $q_{\mathrm{h},m} = \mathcal{N}(\pmb {\nu}_m,\mathrm{diag}(\pmb {\rho}_{\mathrm{m}}))$ for every training instance $\mathcal{D}_m$ . Initialize: $p_{\mathrm{h}} = \mathcal{N}(\pmb {\mu},\mathrm{diag}(\pmb {\sigma}))$ . Initialize: $\pmb{A}$ , $\phi$ . repeat until convergence
# Step 1: Optimize posteriors, linear reparameterization matrix, and upsampling network $\{\pmb {\nu}_m,\pmb {\rho}_m\}_{m = 1}^M,\pmb {A},\phi \gets \arg \min_{\{\pmb {\nu}_m,\pmb {\rho}_m\}_{m = 1}^M,\pmb {A},\phi}\left\{\frac{1}{M}\sum_{m = 1}^M\mathcal{L}(\mathcal{D}_m,q_{\mathrm{h},m},p_{\mathrm{h}},\pmb {A},\phi ,\beta)\right\}$ . ▷Optimize by Equation (6)
# Step 2: Update prior $\pmb {\mu}\gets \frac{1}{M}\sum_{m = 1}^{M}\pmb {\nu}_{m},\quad \pmb {\sigma}\gets \frac{1}{M}\sum_{m = 1}^{M}\Big[(\pmb {\nu}_{m} - \pmb {\mu})^{2} + \pmb {\rho}_{m}\Big].$ ▷Update by Equation (7)
# Step 3: Update $\beta$ $\bar{\delta} = \frac{1}{M}\sum_{m = 1}^{M}D_{\mathrm{KL}}[q_{\mathrm{h},m}||p_{\mathrm{h}}]$ . ▷Calculate the average training KL
if $\bar{\delta} >C$ then $\beta \gets \beta \times (1 + \tau_C)$ ▷Increase $\beta$ if budget is exceeded
end if
if $\bar{\delta} < C - \epsilon_C$ then $\beta \gets \beta /(1 + \tau_C)$ ▷Decrease $\beta$ if budget is not fully occupied
end if
end repeat
Return: $p_{\mathrm{h}} = \mathcal{N}(\pmb {\mu},\mathrm{diag}(\pmb {\sigma})),\pmb {A},\phi$

# C SUPPLEMENTARY EXPERIMENTAL DETAILS

# C.1 DATASETS AND MORE DETAILS ON EXPERIMENTS

In this section, we describe the dataset and our experimental settings. We depict the upsampling network we used in Figure 6 and summarize the hyperparameters for each modality in Table 2. Besides, we present details for the baselines in Appendix C.2.

Note, that as the proposed linear reparameterization yields a full-covariance Gaussian posterior over the weights in the INR, the local reparameterization trick (Kingma et al., 2015) is not applicable in RECOMBINER. Therefore, in the above experiments, when inferring the posteriors of a test signal, we employ a Monte Carlo estimator with 5 samples to estimate the expectation in $\beta$ -ELBO in Equation (1). While during the training stage, we still use 1 sample. In Appendix D.3, we provide an analysis of the sample size’s influence. It is worth noting that using just 1 sample during inferring does not significantly deteriorate performance, and therefore we have the flexibility to reduce the sample size when prioritizing encoding time, with marginal performance impact.

CIFAR-10: CIFAR-10 is a set of low-resolution images with a size of $3 2 \times 3 2$ . It has a training set of 50,000 images and a test set of 10,000 images. We randomly select 15,000 images from the training set for the training stage and evaluate RD performance on all test images. we use SIREN network (Sitzmann et al., 2020) with 4 layers and 32 hidden units as the INR architecture.

Kodak: Kodak dataset is a commonly used image compression benchmark, containing 24 images with resolutions of either $7 6 8 \times 5 1 2$ or $5 1 2 \times 7 6 8$ . In our experiments, we split each images into 96 patches with size $6 4 \times 6 4$ . Lacking a standard training set, we randomly select and crop 83 images with the same size (splitting into 7,968 patches) from the DIV2K dataset (Agustsson & Timofte, 2017) as the training set. We compress each Kodak image in $6 4 \times 6 4$ patches. For each patch, we use the same INR setup as that for CIFAR-10, i.e., SIREN network (Sitzmann et al., 2020) with 4 layers and 32 hidden units. Besides, we apply a three-level hierarchical Bayesian model to Kodak

patches. The lowest level has 96 patches. Every 16 $\left( 4 \times 4 \right)$ patches are grouped together in the second level, and in total there are 6 groups. The highest level consists of a global representation for the entire image.

Audio: LibriSpeech (Panayotov et al., 2015) is a speech dataset recorded at a 16kHz sampling rate. We follow the experiment settings by Guo et al. (2023), taking the first 3 seconds of every recording, corresponding to 48,000 audio samples. We compress each audio clip with 60 patches, each of which has 800 audio samples. For each patch, we use the same INR architecture as CIFAR-10 except the output of the network has only one dimension. We train RECOMBINER on 197 training instances (corresponding to 11,820 patches) and evaluate it on the test set split by Guo et al. (2023), consisting of 24 instances. We also apply a three-level hierarchical model. The lowest level consists of 60 patches. Every 4 patches are grouped together in the second level, and in total there are $6 0 / 4 = 1 6$ groups. The highest level consists of a global representation for the entire signal.

Video: UCF-101 (Soomro et al., 2012) is a dataset of human actions. It consists of 101 action classes, over 13k clips, and 27 hours of video data. We follow Schwarz et al. (2023) center-cropping each video clip to $2 4 0 \times 2 4 0 \times 2 4$ and then resizing them to $1 2 8 \times 1 2 8 \times 2 4$ . Then we compress each clip with $1 6 \times 1 6 \times 2 4$ patches. We train RECOMBINER on 75 video clips (4,800 patches) and evaluate it on 16 randomly selected clips. For each patch, we still use the INR with 4 layers and 32 hidden units. We also apply the three-level hierarchical model. The lowest level consists of 64 patches. Every $1 6 \mathrm { ~ 4 ~ } \times \mathrm { ~ 4 ~ }$ patches are grouped together in the second level, and in total, there are 4 groups. The highest level consists of a global representation for the entire clip. 3D Protein structure: We evaluate RECOMBINER on the Saccharomyces cerevisiae proteome from the AlphaFold DB $\mathbf { v } 4 ^ { 3 }$ . To standardize the dataset, for each protein, we take the $\mathbf { C } \alpha$ atom of the first 96 residues (i.e., amino acids) as the target data to be compressed. The input coordinates are the indices of the $\mathbf { \boldsymbol { C } } \alpha$ atoms (varying between 1-96, and normalized between 0-1) and the outputs of INRs are their corresponding 3D coordinates. We randomly select 1,000 structures as the test set and others as the training set. We still use the same INR architecture as CIFAR-10, i.e., SIREN network with 4 layers and 32 hidden units in each layer. We use the standard MSE as the distortion measure. Note that our method can also be extended to take the fact that the 3D structure is rotation and translation invariant into account by using different losses.

![](images/868e8975cd45047d7609f9dc894c03078d2815ae786d5678bf0a56747d708660.jpg)  
Figure 6: Architecture of the up-sampling network $\phi$ for learnable positional encodings. The numbers in the convolution layer represent the number of input channels, the number of output channels, and kernel size respectively. same padding mode is used in all convolution layers. The kernel dimension depends on the modality, for instances, we use kernels with sizes of 5, 3, 3 for audio and proteins, kernels with sizes of $5 \times 5$ , $3 \times 3$ , $3 \times 3$ for images, and kernels with sizes of $5 \times 5 \times 5$ , $3 \times 3 \times 3$ , $3 \times 3 \times 3$ for video.

# C.2 BASELINE SETTINGS

The baseline performances, including JPEG2000, BPG, COIN, $\mathrm { C O I N + + }$ , Balle et al. ´ (2018) and Cheng et al. (2020) on CIFAR-10 and Kodak, and MP3 and $\mathrm { C O I N + + }$ on the full test set of LibriSpeech, are taken from the $\mathrm { C O I N + + }$ ’s GitHub repo4. Statistics for VC-INR and MSCN are pro-

Table 2: Hyperparameters for images, audio, video, and protein structure compression.   

<table><tr><td rowspan="2"></td><td colspan="2">Image</td><td rowspan="2">Audio</td><td rowspan="2">Video</td><td rowspan="2">Protein</td></tr><tr><td>Cifar-10</td><td>Kodak</td></tr><tr><td colspan="6">Patching</td></tr><tr><td>patch or not</td><td>X</td><td>✓</td><td>✓</td><td>✓</td><td>X</td></tr><tr><td>patch size</td><td>\</td><td>64 × 64</td><td>800</td><td>16 × 16 × 24</td><td>\</td></tr><tr><td>hierarchical model levels</td><td>\</td><td>3</td><td>3</td><td>3</td><td>\</td></tr><tr><td>number of patches (lowest level)</td><td>\</td><td>96</td><td>60</td><td>64</td><td>\</td></tr><tr><td>number of groups of patches (middle level)</td><td>\</td><td>6</td><td>16</td><td>4</td><td>\</td></tr><tr><td>number of groups of groups (highest level)</td><td>\</td><td>1</td><td>1</td><td>1</td><td>\</td></tr><tr><td colspan="6">Positional Encodings</td></tr><tr><td>latent positional encoding shape</td><td>128 · 2 · 2</td><td>128 · 4 · 4</td><td>128 · 50</td><td>128 · 1 · 1 · 1</td><td>128 · 6</td></tr><tr><td>latent positional encoding param number</td><td>512</td><td>2560</td><td>6400</td><td>128</td><td>768</td></tr><tr><td>upsampled positional encoding shape</td><td>16 × 32 × 32</td><td>16 × 64 × 64</td><td>16 × 800</td><td>16 × 16 × 16 × 24</td><td>16 × 96</td></tr><tr><td colspan="6">INR Architecture</td></tr><tr><td>layers</td><td></td><td></td><td>4</td><td></td><td></td></tr><tr><td>hidden units</td><td></td><td></td><td>32</td><td></td><td></td></tr><tr><td>Fourier embeddings dimension</td><td>16</td><td>16</td><td>16</td><td>18 (16/3 is not integer)</td><td>16</td></tr><tr><td>output dimension</td><td>3</td><td>3</td><td>1</td><td>3</td><td>1</td></tr><tr><td>number of parameters</td><td>3267</td><td>3267</td><td>3201</td><td>3331</td><td>3201</td></tr><tr><td colspan="6">Training Stage</td></tr><tr><td>training size</td><td>15000</td><td>83 (7968 patches)</td><td>197 (11820 patches)</td><td>75 (4800 patches)</td><td>4691</td></tr><tr><td>epochs</td><td></td><td></td><td>550</td><td></td><td></td></tr><tr><td>optimizer</td><td></td><td></td><td>Adam (lr=0.0002)</td><td></td><td></td></tr><tr><td>sample size to estimate β-ELBO</td><td></td><td></td><td>1</td><td></td><td></td></tr><tr><td>gradient iteration between updating prior</td><td></td><td></td><td>100</td><td></td><td></td></tr><tr><td>the first gradient iteration</td><td></td><td></td><td>200</td><td></td><td></td></tr><tr><td>initial posterior variance</td><td></td><td></td><td>9 × 10-6</td><td></td><td></td></tr><tr><td>initial posterior mean</td><td></td><td></td><td>SIREN initialization</td><td></td><td></td></tr><tr><td>initial A[l] values</td><td></td><td></td><td>A ~ U(-1/a, 1/a), a = d_in d_out where</td><td></td><td></td></tr><tr><td>εC</td><td>0.3 bpp</td><td>0.05 bpp</td><td>0.5 kbps</td><td>0.3 bpp</td><td>0.3 bpa</td></tr><tr><td>β</td><td></td><td></td><td>Adaptively adjusted. Initial value 1 × 10-8</td><td></td><td></td></tr><tr><td colspan="6">Posterior Inferring and Compression Stage</td></tr><tr><td>gradient descent iteration</td><td></td><td></td><td>30000</td><td></td><td></td></tr><tr><td>optimizer</td><td></td><td></td><td>Adam (lr=0.0002)</td><td></td><td></td></tr><tr><td>sample size to estimate β-ELBO</td><td></td><td></td><td>5</td><td></td><td></td></tr><tr><td>blocks per signal</td><td>{19,46,60,98,123,214,281}</td><td>{1819, 3187,4373,7770,12004, 23898}</td><td>{1066, 1999,4146, 8182}</td><td>{2827, 5992,14858, 29073}</td><td>{67, 211, 364503, 637}</td></tr><tr><td>(total number of blocks)</td><td></td><td></td><td>16 bits</td><td></td><td></td></tr><tr><td>bits per block</td><td></td><td></td><td>{17, 30,41, 73,114, 233}</td><td>{15, 31,64, 122}</td><td>{34, 71,198, 409}</td></tr><tr><td>blocks in the lowest level (patch)</td><td>\</td><td>{17, 34,52, 102,145, 211}</td><td>{5, 5,14, 50}</td><td>{109, 284,427, 561}</td><td>\</td></tr><tr><td>blocks in the middle level</td><td>\</td><td>{85,103,125, 150,190, 264}</td><td>{31, 64,96, 112}</td><td>{215, 312,478, 653}</td><td>\</td></tr><tr><td>blocks in the highest level</td><td>\</td><td></td><td></td><td></td><td></td></tr></table>

vided by the authors in the paper. We also include a comparison of RECOMBINER and COMBINER on 24 test audio clips since the authors of COMBINER did not test on the full test set. For this comparison, the performances of COMBINER and MP3 on 24 test audio clips are provided by the authors of COMBINER.

Below, we describe details about the baseline of the video and protein structure compression.

# C.2.1 VIDEO BASELINES

Video compression baselines are implemented by ffmpeg (Tomar, 2006), with the following commands.

# H.264 (best speed):

ffmpeg.exe -i INPUT.avi -c:v libx264 -preset ultrafast -crf $CRF OUTPUT.mkv

# H.265 (best speed):

ffmpeg.exe -i INPUT.avi -c:v libx265 -preset ultrafast -crf $CRF OUTPUT.mkv

# H.264 (best quality):

ffmpeg.exe -i INPUT.avi -c:v libx264 -preset veryslow -crf $CRF OUTPUT.mkv

# H.265 (best quality):

ffmpeg.exe -i INPUT.avi -c:v libx265 -preset veryslow -crf $CRF OUTPUT.mkv

The argument $\$ 0\mathrm { R F }$ varies in 15 20 25 30 35 40.

# C.2.2 PROTEIN BASELINES

Softwares implementing PIC, PDC and Foldcomp are available at https://github. com/lukestaniscia/PIC, https://github.com/kad-ecoli/pdc and https:// github.com/steineggerlab/foldcomp.

PIC first employs a lossy mapping, converting the 3D coordinates of atoms to an image, and then lossless compresses the image in PNG format. We use the PNG image size to calculate the bitrate.

As for PDC and Foldcomp, since they directly operate on PDB files containing other information like the headers, sequences, B factor, etc., we cannot use the file size directly. Therefore, we use their theoretical bitrates as our baseline. Below we present how we calculate their theoretical bitrates.

PDC uses three 4-byte integers to save the coordinates of the first $\mathbf { C } \alpha$ atom, and three 1-byte integers for coordinate differences of all remaining $\mathbf { \boldsymbol { C } } \alpha$ atoms. Therefore, in theory, for a 96-residue length protein, each $\mathbf { \boldsymbol { C } } \alpha$ atom is assigned with $( 8 \times 3 \times 9 5 + 4 \times 8 \times 3 \times 1 ) / 9 6$ bits.

Foldcomp compresses the quantized dihedral/bond angles for each residue. Every residue needs 59 bits. Besides, Foldcomp saves uncompressed coordinates for every 25 residues as anchors, which requires 36 bytes. Therefore, the theoretical number of bits assigned to each $\mathbf { \boldsymbol { C } } \alpha$ is given by $( 3 6 \times$ $8 \dot { + } 5 9 \times 2 5 \dot { ) } / 2 5$ . However, since Foldcomp is designed to encode all backbone atoms (C, N, Cα) instead of merely $\mathbf { \boldsymbol { C } } \alpha$ , it is unfair to compare in this way. We thus also report its performance on all backbone atoms for reference.

# C.3 ABLATION STUDY SETTINGS

In this section, we describe the details settings for ablation studies in Figures 5b and 5c.

Experiments without Linear Reparameterization: We simply set $\mathbf { w } = \mathbf { h } _ { \mathbf { w } }$ without the linear matrix $\pmb { A }$ . Besides, since in this case, w follows mean-field Gaussian, we use the local reparameterization trick with 1 sample to reduce the variance during both training and inferring.

Experiments without Positional Encodings: Recall that the inputs of INRs in RECOMBINER is the concatenation of Fourier transformed coordinates $\gamma ( \mathbf { x } _ { i } )$ and the upsampled positional encodings at the corresponding position ${ \bf z } _ { i } = \phi ( { \bf h } _ { \bf z } ) _ { { \bf x } _ { i } }$ . In the experiments without positional encodings, we only input the Fourier transformed coordinates to the INR. To keep the INR size consistent, we also increase the dimension of the Fourier transformation, so that $\dim ( { \bar { \gamma } } ^ { \prime } ( \mathbf { x } _ { i } ) )  \dim ( \gamma ( \mathbf { x } _ { i } ) ) + \dim ( \mathbf { z } _ { i } )$ . Also, we no longer need to train the upsampling network $\phi$ .

Experiments without Hierarchical Model: We assume all patch-INRs are independent and simply assign independent mean-field Gaussian priors and posteriors over ${ \bf h } _ { \bf w } ^ { ( \pi ) }$ for each patch.

Experiments without Random Permutation across patches: Recall in RECOMBINER, for each level in the hierarchical model, we stack the representations together into a matrix, where each row is one representation. We then (a) apply the same permutation over all rows. This is the same as COMBINER and is to ensure KL is distributed uniformly across the entire representation for each patch. Then (b) for each column, we apply its own permutation to encourage KL to be distributed uniformly across patches. In the ablation study, we do not only apply the permutation in (b) but still perform the permutation in (a).

# D SUPPLEMENTARY EXPERIMENTS AND RESULTS

# D.1 METHODS VISUALIZATION

![](images/6a08c43fecfaf22d3a0cf70f8f8916feb382d84a5dad2a6e0f0a0ec44138b0a6.jpg)

![](images/b1723d3e93a163698242e97a03ffe7622d9bad3489acdc38993f44741cf5fed2.jpg)

![](images/425f52145081cc428ca1d542310e5d36c28524cd925551c7c4e8bd53c05d8e29.jpg)

![](images/4f013f187170eb7604634fc46a237ba2c1d34711c52192af35f54a19fea6d56b.jpg)  
(a) Visualization of 4 channels in the upsampled positional encodings for kodim03 at 0.488 bpp. Patches are stitched together for a clearer visualization.

![](images/6a95e7be423265f55797d6a045168e0be317b566146c90221884fde324fcf0a5.jpg)  
(b) Visualization of the information contained in encoded $\mathbf { h } _ { \mathbf { w } }$ for kodim03 at 0.488 bpp. Patches are stitched together.

![](images/f9daf9aac394737c76875ea25284afec7cb5b0b45ec8f99e2d5fda0298f13349.jpg)  
(c) Visualization of $A ^ { [ 2 ] }$ at 0.074 bpp.

![](images/2a7b082fb85b2155e42266a003f95f252d14d33804163c229241c78fecc040c6.jpg)  
(d) Visualization of $A ^ { [ 2 ] }$ at 0.972 bpp.   
Figure 7: Visualizations.

In this section, we bring insights into our methods by visualizations. Recall that each signal is represented by $\mathbf { h } _ { \mathbf { Z } }$ and $\mathbf { h } _ { \mathbf { w } }$ together in RECOMBINER. We visualize the information contained in each of them. Besides, we visualize the linear transform $\pmb { A }$ to understand how it improves performances.

Positional encodings: We take kodim03 at 0.488 bpp as an example, and visualize 4 channels of its upsampled positional encodings $\phi ( \mathbf { h } _ { \mathbf { z } } )$ in Fig 7a. Interestingly, before fed into the INR, the positional

encodings already present a pattern of the image. This is an indication of how the learnable positional encodings help with the fitting. When the target signal is intricate, and there is a strict bitrate constraint, the INR capacity is insufficient for learning the complex mapping from coordinates to signal values directly. On the other hand, when combined with positional encodings, INR simply needs to extract, combine, and enhance this information, instead of “creating” information from scratch. This aligns with the findings of the ablation study, which indicate that learnable positional encodings have a more significant impact on CIFAR-10 at low bitrates and the Kodak dataset, but a small effect on CIFAR-10 at high bitrates.

Information contained in $\mathbf { h } _ { \mathbf { w } }$ : To visualize the information contained in $\mathbf { h } _ { \mathbf { w } }$ , we also take kodim03 at 0.488 bpp as an example. We reconstruct the image using $\mathbf { h } _ { \mathbf { w } }$ for this image but mask out $\mathbf { h } _ { \mathbf { Z } }$ by the prior mean. The image reconstructed in this way is shown in Fig 7b.

From the figure, we can clearly see $\mathbf { h } _ { \mathbf { w } }$ mostly captures the color specific to each patch, in comparison to the positional encodings containing information more about edges and shapes. Moreover, interestingly, we can see patches close to each other share similar patterns, indicating the redundancy between patches. This explains why employing the hierarchical model provides substantial gains, especially when applying it together with positional encodings.

Linear Transform A: To interpret how the linear reparameterization works, we take the Kodak dataset as an example, and visualize $\pmb { A }$ for the second layer (i.e., $A ^ { [ 2 ] }$ ) at 0.074 and 0.972 bpp in Fig 7c and 7d. Note that this layer has 32 hidden units and thus $A ^ { [ 2 ] }$ has a shape of $1 0 5 6 \times 1 0 5 6$ . We only take a subset of $1 5 0 \times 1 5 0$ in order to have a clearer visualization. Recall $\mathbf { w } = \mathbf { h } _ { \mathbf { w } } A$ , and thus rows correspond to dimensions in $\mathbf { h } _ { \mathbf { w } }$ and columns correspond to dimensions in w.

It can be seen that when the bitrate is high, many rows in $\pmb { A }$ are active, enabling a flexible model. Conversely, at lower bitrates, many rows become 0, effectively pruning out corresponding dimensions. This explains clearly how A contributes to improve the performance: first, A greatly promotes parameter sharing. For instance, at low bitrates, merely 10 percent of the parameters get involved in constructing the entire network. Second, the pruning in $\mathbf { h } _ { \mathbf { w } }$ is more efficient than that in w directly. The predecessor of RECOMBINER, i.e., COMBINER, utilizes standard Bayesian neural networks. It controls its bitrates by pruning or activating the hidden units. When a unit is pruned, the entire column in the weight matrix will be pruned out (Trippe & Turner, 2017). In other words, in COMBINER, the pruning in w is always conducted in chunks, which highly limits the flexibility of the network. On the contrary, in our approach, the linear reparameterization enables a direct pruning or activating of each dimension in $\mathbf { h } _ { \mathbf { w } }$ individually, ensuring the flexibility of INR while effectively managing the rate.

Another interesting observation is the matrix $\pmb { A }$ essentially learns a low-rank pattern without manual tuning. This is in comparison with VC-INR (Schwarz et al., 2023) where the low-rank pattern is explicitly enforced by manually setting the LoRA-style (Hu et al., 2021) modulation.

# D.2 EFFECTIVENESS OF RANDOM PERMUTATION

In this section, we provide an example illustrating the effectiveness of random permutation across patches. Specifically, we encode kodim23 at 0.074 bpp, both with and without random permutation, and visualize their residual images in Figure 8. We can see that, without permutation, the residuals for complex patches are significantly larger than simpler patches. This is due to the fact that, in RECOMBINER, the bits allocated to each patch are merely determined by the number of blocks, which is shared across all the patches. On the other hand, after the permutation, we can see a more balanced distribution of residuals across patches: complex patches achieve better reconstructions, whereas simple patches’ performances only degrade marginally. This is because, after the permutation across patches, each block can have different patches’ representations, enabling an adaptive allocation of bits across patches. Overall, random permutation yields a 1.00 dB gain on this image.

# D.3 INFLUENCE OF SAMPLE SIZE

As discussed in Appendix C.1, in our experiments, we use 5 samples to estimate the expectation in the $\beta$ -ELBO in Equation (1), when inferring the posterior of a test datum. Here, we provide the RD

![](images/277ad1c60e6b4cab96d8814577b3962f899463ff7de485b068861caea6ff853a.jpg)  
(a) with permutation, PSNR 29.16 dB

![](images/91e0f2fc66009caae0a16f6ca431998056a0c7be19cc16857cbd7d4ec3715644.jpg)  
(b) without permutation, PSNR 28.16 dB   
Figure 8: Comparison of residuals of kodim23 at 0.074 bpp, with and without random permutation across patches.

curve using 1, 5 and 10 samples, on 500 randomly selected Cifar-10 test images and kodim03 as examples, to illustrate the influence of different choices of sample sizes.

As shown in Figure 9, the sample size mainly impacts the performance at high bitrates. Besides, further increasing the sample size to 10 only brings a minor improvement. Therefore, we choose 5 samples in our experiments to balance between encoding time and performance. It is also worth noting that using just 1 sample does not significantly reduce the performance. Therefore, we have the flexibility of choosing smaller sample sizes when prioritizing encoding time, with minor performance impacts.

![](images/90d91bd74f202ca947ceefea03e23a8cef5f1eb9a7fbf9422e67638a1a04a09c.jpg)  
(a) CIFAR-10

![](images/e9441065309934339e979cf089082acc6cd58a67238285eaa91973e8fbec0587.jpg)  
(b) kodim03   
Figure 9: Influence of Sample size. (a) RD curve evaluated on 500 randomly selected CIFAR-10 images. (b) RD curve evaluated on kodim03.

# D.4 ROBUSTNESS DURING TRAINING

Different from previous INR-based codecs based on MAML (Finn et al., 2017) including $\mathrm { C O I N + + }$ (Dupont et al., 2022), MSCN (Schwarz & Teh, 2022) and VC-INR (Schwarz et al., 2023), our proposed RECOMBINER does not require nested gradient descent and thus features higher stability during training period.

To demonstrate this advantage, we present a visualization of the average $\beta$ -ELBO during training on CIFAR-10 across three bitrates in Figure 10. We can see that the training curves exhibit an initial dip followed by a consistent increase. The dip at the beginning is a result of our adjustment of $\beta$ during training (Step 3 in Algorithm 1). Importantly, this adjustment does not impact training robustness; and we can see that $\beta$ is quickly adjusted, and the training proceeds smoothly.

![](images/1c345b1d74e0effba3d4b178a93d3bfbeac8b4995b58cffb819347cf28ffd1b8.jpg)  
(a) $\beta$ -ELBO w.r.t. training steps.

![](images/95fc6cc3b8d6838fdcd5c300f9f6e5aeac813308e0acf44dbc22a76809c3f80d.jpg)  
(b) Zoom-in plot.   
Figure 10: Average training $\beta$ -ELBO on Cifar-10 at three different bitrates. The initial dip is because we also adjust $\beta$ during training to ensure the coding budget (Step 3 in Algorithm 1). We can see the initial $\beta$ quickly adjusts in the first several steps, and then the training proceeds smoothly.

# D.5 CODING TIME

In this section, we provide details regarding the encoding and decoding time of RECOMBINER. The encoding speed is measured on a single NVIDIA A100-SXM-80GB GPU. On CIFAR-10 and protein structures, we compress signals in batch, with a batch size of 500 images and 1,000 structures, respectively. On Kodak, audio, and video datasets, we compress each signal separately. We should note that the batch size does not influence the results. Posteriors of signals within one batch are optimized in parallel, and their gradients are not crossed. The decoding speed is measured per signal on CPU.

Similar to COMBINER, our approach features a high encoding time complexity. However, the decoding process is remarkably fast, even on CPU, matching the speed of COIN and COMBINER. Note that the decoding time listed here encompasses the retrieval of samples for each block. In practical applications, this process can be implemented and parallelized using lower-level languages such as $\mathrm { C } { + + }$ or C, which can lead to further acceleration of execution.

Table 3: Coding time for CIFAR-10.   

<table><tr><td>Bitrate</td><td>Encoding Time (GPU, 500 instances)</td><td>Decoding Time (CPU, per instance)</td></tr><tr><td>0.297 bpp</td><td>~63 min</td><td>0.00386 s</td></tr><tr><td>0.719 bpp</td><td>~65 min</td><td>0.00429 s</td></tr><tr><td>0.938 bpp</td><td>~68 min</td><td>0.00461 s</td></tr><tr><td>1.531 bpp</td><td>~72 min</td><td>0.00514 s</td></tr><tr><td>1.922 bpp</td><td>~75 min</td><td>0.00581 s</td></tr><tr><td>3.344 bpp</td><td>~87 min</td><td>0.00776 s</td></tr><tr><td>4.391 bpp</td><td>~93 min</td><td>0.01050 s</td></tr></table>

Table 4: Coding time for Kodak.   

<table><tr><td>Bitrate</td><td>Encoding Time (GPU, per instance, 96 patches)</td><td>Decoding Time (CPU, per instance)</td></tr><tr><td>0.074 bpp</td><td>~59 min</td><td>0.25848 s</td></tr><tr><td>0.130 bpp</td><td>~64 min</td><td>0.29117 s</td></tr><tr><td>0.178 bpp</td><td>~67 min</td><td>0.30875 s</td></tr><tr><td>0.316 bpp</td><td>~72 min</td><td>0.29690 s</td></tr><tr><td>0.488 bpp</td><td>~80 min</td><td>0.34237 s</td></tr><tr><td>0.972 bpp</td><td>~92 min</td><td>0.41861 s</td></tr></table>

Table 5: Coding time for Audio.   

<table><tr><td>Bitrate</td><td>Encoding Time (GPU, per instance, 50 patches)</td><td>Decoding Time (CPU, per instance)</td></tr><tr><td>5.69 kbps</td><td>~18 min</td><td>0.05564 s</td></tr><tr><td>10.66 kbps</td><td>~21 min</td><td>0.06003 s</td></tr><tr><td>22.11 kbps</td><td>~22 min</td><td>0.06166 s</td></tr><tr><td>43.64 kbps</td><td>~22 min</td><td>0.07350 s</td></tr></table>

Table 6: Coding time for Video.   

<table><tr><td>Bitrate</td><td>Encoding Time (GPU, per instance, 64 patches)</td><td>Decoding Time (CPU, per instance)</td></tr><tr><td>0.115 bpp</td><td>~49 min</td><td>0.31936 s</td></tr><tr><td>0.244 bpp</td><td>~62 min</td><td>0.33416 s</td></tr><tr><td>0.605 bpp</td><td>~78 min</td><td>0.33448 s</td></tr><tr><td>1.183 bpp</td><td>~102 min</td><td>0.35665 s</td></tr></table>

Table 7: Coding time for Protein.   

<table><tr><td>Bitrate</td><td>Encoding Time (GPU, 1000 instance)</td><td>Decoding Time (CPU, per instance)</td></tr><tr><td>11.17 bpa</td><td>~72 min</td><td>0.00704 s</td></tr><tr><td>35.17 bpa</td><td>~123 min</td><td>0.00948 s</td></tr><tr><td>60.67 bpa</td><td>~175 min</td><td>0.01429 s</td></tr><tr><td>83.83 bpa</td><td>~226 min</td><td>0.01778 s</td></tr><tr><td>106.17 bpa</td><td>~274 min</td><td>0.02014 s</td></tr></table>

# E THINGS WE TRIED THAT DID NOT WORK

• in RECOMBINER, we apply linear reparameterization on INR weights, which transfers the weights linearly into a transformed space. Perhaps a natural extension is to apply more complex transformations, e.g., neural networks, or flows. We experimented with this idea, but it did not provide gains over the linear transformation.   
• in RECOMBINER, we propose a hierarchical Bayesian model, equivalent to assigning hierarchical hyper-priors and inferring the hierarchical posteriors over the means of the INR weights. A natural extension can be assigning hyper-priors/posteriors to both means and variances. But we did not find any gain by this.   
• in RECOMBINER, the hierarchical Bayesian model is only applied to the latent INR weights $\mathbf { h } _ { \mathbf { w } }$ . It is natural to apply the same hierarchical structure to the latent positional encodings $\mathbf { h _ { z } }$ . However, we found it does not provide visible gain.

# F MORE RD CURVES

Here, we show the full-resolution RD curves for image compression in Figures 11 and 12. Besides, we also provide a further comparison between RECOMBINER with COMBINER on 24 test audio clips from LibriSpeech in Figure 13.

![](images/fb64c376796807730ef5d73a59d06d16ee54ce5fdf4f7aeb76f2ce6941e2e387.jpg)

![](images/20bf7b31ade587ddcabcd57c0940924a09a2f6abc26707f03496c5ba19822450.jpg)  
Figure 11: RD curve on CIFAR-10.

![](images/4ed2560059d36aea0d51c6feae6a52002b9d90d558c288e5783be4a13b2ea6b3.jpg)

![](images/58208063d819d0bf38a383eaf216479d368f74754fcf216c254a42fe3f6503bb.jpg)  
Figure 12: RD curve on Kodak.

![](images/6bb034907f92165469cadca168963c36df97286d7718677d665b8bff7f6ee9fb.jpg)  
Figure 13: RD curve of MP3, COMBINER and RECOMBINER on 24 test audio clips from LibriSpeech test set.

# G RD VALUES

# CIFAR-10:

$$
\begin{array}{l} \text {r a t e} = [ 0. 2 9 7, 0. 7 1 9, 0. 9 3 8, 1. 5 3 1, 1. 9 2 2, 3. 3 4 4, 4. 3 9 1 ] \\ \mathrm {P S N R} = [ 2 3. 5 9 2, 2 7. 2 2 2, 2 8. 5 0 5, 3 0. 9 1 1, 3 2. 1 6 8, 3 5. 7 3 2, 3 8. 1 3 9 ] \\ \end{array}
$$

# Kodak:

$$
\begin{array}{l} \text {r a t e} = [ 0. 0 7 4, 0. 1 3 0, 0. 1 7 8, 0. 3 1 6, 0. 4 8 8, 0. 9 7 2, 1. 5 6 7, 3. 3 2 0 ] \\ \begin{array}{l} \text {P S N R} = [ 2 6. 1 5 8, 2 7. 6 5 3, 2 8. 5 9 4, 3 0. 4 3 9, 3 1. 9 5 3, 3 4. 5 4 0, 3 6. 5 4 7, \\ 4 0. 4 2 6 ] \end{array} \\ \end{array}
$$

# Audio:

# On full test set:

$$
\begin{array}{l} \text {r a t e} = [ 5. 6 8 5, 1 0. 6 6 1, 2 2. 1 1 2, 4 3. 6 3 7 ] \\ \mathrm {P S N R} = [ 4 2. 6 1 2, 4 7. 1 0 1, 5 2. 1 9 6, 5 8. 1 9 5 ] \\ \end{array}
$$

On 24 test examples (to compare with COMBINER):

$$
\begin{array}{l} \text {r a t e} = [ 5. 1 6 8, 1 0. 8 0 5, 2 2. 1 1 2, 4 3. 6 3 7 ] \\ \mathrm {P S N R} = [ 4 2. 7 8 9, 4 7. 1 0 6, 5 2. 2 0 6, 5 8. 3 2 7 ] \\ \end{array}
$$

# Video:

$$
\begin{array}{l} \text {r a t e} = [ 0. 1 1 5, 0. 2 4 4, 0. 6 0 5, 1. 1 8 3 ] \\ \mathrm {P S N R} = [ 2 8. 7 2 2, 3 1. 4 9 4, 3 5. 7 1 7, 3 9. 1 7 1 ] \\ \end{array}
$$

# Protein:

$$
\begin{array}{l} \text {r a t e} = [ 1 1. 1 7, 3 5. 1 7, 6 0. 6 7, 8 3. 8 3, 1 0 6. 1 7 ] \\ \mathrm {R M S D} = [ 0. 9 2 4 2, 0. 1 3 8 8, 0. 0 7 0 9, 0. 0 5 0 6, 0. 0 4 3 6 ] \\ \end{array}
$$

# H MORE DECODED EXAMPLES

# H.1 CIFAR-10

![](images/6b129e0257caac42c78b069191111d7c83ce70807bd93c135cf3fefc10a30133.jpg)  
Figure 14: Decoded CIFAR-10 images and residuals.

# H.2 KODAK

![](images/9013ad992ba63fbe9e7b71228a16d76e12891119d220f830fd6afc187c6bc3eb.jpg)  
(b) Decoded images and residuals of kodim23.   
Figure 15: Examples of decoded Kodak images and their residuals.

# H.3 AUDIO

Table 8: Decoded audio examples.   

<table><tr><td></td><td colspan="2">Decoded Audios</td><td rowspan="2">Ground Truth</td></tr><tr><td>5.17 kbps, 46.78 dB</td><td>10.81 kbps, 51.53 dB</td><td>22.11 kbps, 56.45 dB</td></tr><tr><td>here</td><td>here</td><td>here</td><td>here</td></tr></table>

# H.4 VIDEO

![](images/0cf4ed6f770d0e94d3dc279c8d7589f3289d5798d50b3bdf1cfad1cf51f18f47.jpg)

![](images/2689d472b11d4f712ebae12b653b32b6f94395b3fe30f13036020e25874aee0e.jpg)

![](images/7ac2e82c44c3706fd6114526f40b08bd031d8d1960c418e1980721056711c716.jpg)

![](images/de93e0d48583ef6088ae91b0033ff65ce8ce7faa412a7b45cb377777d462e90e.jpg)

![](images/c10f59be82027427268cb72a1012514a50f7cbb2725bf07ec302a989d821e040.jpg)

![](images/552edccf1d91a813b8293b68d8cb44530d0f09465dc293ed9b3af72c93dc4970.jpg)

![](images/34f4f53d2296220546bbe42755b43291b7f10966e04b207de5ea65278ee5aeff.jpg)  
Figure 16: Examples of decoded videos and residuals. Animation visualization is available here.

# H.5 PROTEIN STRUCTURE

![](images/62035ea0adb8bf1723ec3ae4c78d2fb8b6f589b0ef50cb8c535312ad5d69dbbb.jpg)  
11.17 bits per atom; RMSD 0.99 A

![](images/eff546fd54bf278c800c71d6ceada408ed07beff21cf5467d40063bc049e3c09.jpg)  
35.17 bits per atom; RMSD 0.12 A   
■Ground Truth   
Decoded Structure

![](images/6267e8998941b2537eb05bf4f85aa56fa2e412e9b943bc61aa701ba8fa188f1b.jpg)  
60.67 bits per atom; RMSD 0.07 A   
(a) Example 1. 3D view is available at here.

![](images/0e4c11e3d79878df80c6aada8929a4923296deb4acb8c4a95ba6bd9e2ce567ae.jpg)  
11.17 bits per atom;RMSD 0.81 A

![](images/f8d8261798e41b2ff1dc235bd539d71919d75a7757291e6cbc3e6200ad54f77f.jpg)  
35.17 bits per atom; RMSD 0.12 A

![](images/5588d56247536fc16ef11d2946b5d4a6ac9bf6015798b4690f9221b84921e1dd.jpg)  
60.67 bits per atom;RMSD 0.06 A

![](images/c12c1de0f410b533a348ebf3c5a87e55615e81827b66bc05919a83e9f8ee1b68.jpg)  
Decoded Structure   
(b) Example 2. 3D view is available at here.   
Figure 17: Examples of decoded protein structures and their ground truths.