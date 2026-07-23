"""
content_a.py -- Chapters 1 to 5:
Introduction, Literature Review, Dataset, System Architecture, Methodology.
"""

from __future__ import annotations

from docx.enum.text import WD_ALIGN_PARAGRAPH

from report_builder import (
    h1, h2, h3, para, rich, bullets, numbered, code_block, callout,
    figure, table,
)


# =============================================================================
# CHAPTER 1
# =============================================================================

def chapter_1(doc):
    h1(doc, "1", "Introduction", page_break=True)

    para(doc,
         "This chapter establishes the physical basis of the problem, states it formally, motivates why "
         "it is worth solving, and surveys the domains in which a solution has practical value. It closes "
         "by setting out the objectives and scope of the work and the organisation of the remainder of "
         "the report.")

    h2(doc, "1.1", "Thermal and Visible Imaging: Physical Foundations")

    para(doc,
         "A digital image is a record of electromagnetic radiation incident on a sensor. Which radiation, "
         "and by what physical mechanism it arrived, determines entirely what information the resulting "
         "image contains — and, more importantly for this project, what information it can never contain.")

    para(doc,
         "A conventional visible-light camera is a reflectance instrument. It samples the 0.4 to 0.7 "
         "micrometre band and records light that originated elsewhere — from the sun, from a street lamp, "
         "from a flash — struck the surfaces in the scene, and was reflected towards the lens. What the "
         "sensor measures is therefore a product of two independent quantities: the illumination falling "
         "on the scene, and the spectral reflectance, or albedo, of each surface. Colour, in the everyday "
         "sense, is a property of that reflectance. A red car is red because its paint absorbs most "
         "wavelengths and reflects those the human visual system interprets as red. Remove the "
         "illumination and the measurement collapses: in darkness a visible camera records nothing, "
         "because there is no reflected light to record.")

    para(doc,
         "A thermal infrared camera is an emission instrument. It samples the long-wave infrared band, "
         "typically 8 to 14 micrometres, and records radiation the objects in the scene are themselves "
         "emitting by virtue of having a temperature above absolute zero. The Stefan–Boltzmann relation "
         "states that the radiant power emitted per unit area scales with the fourth power of absolute "
         "temperature and linearly with the surface emissivity. A thermal camera therefore requires no "
         "external illumination whatsoever; it works as well at midnight as at noon, and long-wave "
         "infrared penetrates smoke, haze and light fog that would defeat a visible sensor entirely.")

    para(doc,
         "The consequence is a genuine and asymmetric information gap. The thermal image contains "
         "information the visible image lacks — a concealed person behind foliage, an overheating "
         "bearing inside a machine housing, a recently-driven vehicle in a car park at night. The "
         "visible image contains information the thermal image lacks — and this is the direction that "
         "matters here — namely the surface colour and the fine texture of every object in the scene. "
         "Figure 1.1 sets the two modalities side by side.")

    figure(doc, "fig_1_1_modality_gap", 1,
           "Physical comparison of thermal and visible sensing. The two instruments measure different "
           "quantities by different mechanisms; information sampled by one is not necessarily available "
           "to the other.")

    para(doc,
         "Table 1.1 makes the practical consequences of this gap concrete, working through cases that "
         "recur throughout the project.")

    table(doc, 1,
          "Scene content as recorded by each modality, and the implication for translation.",
          ["Scene element", "Thermal record", "Visible record", "Recoverable from thermal?"],
          [
              ["Parked vehicle", "Warm silhouette; engine bay brightest", "Body colour, trim, reflections",
               "**Shape yes; colour no**"],
              ["Human subject", "Bright, high-contrast blob", "Skin tone, clothing colour, facial detail",
               "**Position yes; identity no**"],
              ["Vegetation", "Dark, cool region", "Green foliage, brown bark, seasonal variation",
               "Class yes; exact hue no"],
              ["Glass window", "Opaque; shows glass surface temperature", "Transparent; shows interior and reflections",
               "**No — actively misleading**"],
              ["Road surface", "Near-uniform, retains daytime heat", "Asphalt grey, markings, wear, wetness",
               "Extent yes; markings weakly"],
              ["Shadow", "Absent (an optical, not thermal, phenomenon)", "Strongly present, shapes the whole image",
               "**No**"],
              ["Plastic vs metal at equal temperature", "Indistinguishable", "Clearly different texture and specularity",
               "**No**"],
          ],
          widths=[3.6, 4.2, 4.4, 3.4], font_size=8.5)

    h2(doc, "1.2", "Pseudo-Colouring versus Image Translation")

    para(doc,
         "It is worth distinguishing at the outset between two operations that are superficially similar "
         "and frequently conflated.")

    para(doc,
         "Pseudo-colouring, sometimes called false-colour mapping, is the standard display convention for "
         "thermal imagery. It applies a fixed lookup table that maps each temperature value to a colour "
         "— the familiar “ironbow” or “rainbow” palettes in which cold is blue and hot is white. This is "
         "a deterministic, invertible, information-preserving transformation. It adds no new information "
         "whatsoever; it merely exploits the fact that human observers discriminate hue more readily than "
         "they discriminate grey levels. A pseudo-coloured thermal image still does not look like the "
         "world, and it is not what this project produces.")

    para(doc,
         "Cross-spectral image translation is a fundamentally different operation. It attempts to "
         "synthesise the image a visible-light camera would have captured of the same scene. This "
         "requires inventing information that is genuinely absent from the input, constrained by learned "
         "prior knowledge about what natural scenes look like. It is not invertible, it is not "
         "deterministic, and — critically — it is not uniquely determined by the input. That last "
         "property is the central technical difficulty of the entire project.")

    h2(doc, "1.3", "Problem Statement")

    para(doc,
         "The task can be stated formally. Given a single-channel intensity map I, produce an estimate "
         "Ŷ of the three-channel visible-light image Y that a co-located conventional camera would have "
         "recorded of the same scene at the same instant. Figure 1.2 presents this framing.")

    figure(doc, "fig_1_4_problem_framing", 1,
           "Formal statement of the translation task. The success criterion is structural fidelity "
           "combined with photometric plausibility, not photometric identity with an unobserved ground "
           "truth.", width_cm=15.0)

    para(doc,
         "The success criterion deserves emphasis because it governs how the results in Chapters 10 and "
         "11 must be read. A successful output is one that is structurally faithful to the input and "
         "photometrically plausible as a natural image. It is not required to be photometrically "
         "identical to the true scene, and in the thermal case it cannot be. Judging these outputs by "
         "pixel-wise agreement with ground truth would be judging them against a standard the problem "
         "does not permit.")

    h3(doc, "1.3.1", "The One-to-Many Mapping Problem")

    para(doc,
         "The reason for that qualification is that the inverse mapping is ill-posed in the strict "
         "mathematical sense: the solution is not unique. Consider two cars parked side by side "
         "overnight, one red and one blue. Having reached thermal equilibrium with the surrounding air, "
         "both present essentially identical thermal signatures. The thermal image contains no "
         "information whatsoever that distinguishes them. Any model, of any capacity, trained on any "
         "quantity of data, is therefore being asked to recover a quantity that was never measured.")

    figure(doc, "fig_1_2_one_to_many",  1,
           "The ill-posed inverse mapping. A single thermal observation is consistent with a large family "
           "of visible-light scenes; a deterministic regressor collapses them onto their statistical "
           "mean, whereas a generative model samples from the family.")

    para(doc,
         "This has a direct and important architectural consequence, and it is the principal reason a "
         "diffusion model was selected over the simpler regression baselines surveyed in Chapter 2. A "
         "network trained under a pixel-wise mean-squared-error objective is mathematically obliged to "
         "predict the conditional mean of the target distribution. Where that distribution is genuinely "
         "multi-modal — red, blue, white and black cars all being valid — the conditional mean is a "
         "desaturated grey that resembles none of them. This is the well-documented regression-to-the-"
         "mean failure, and it is why direct regression approaches to colourisation produce characteristically "
         "washed-out results. A generative model instead samples from the distribution, returning one "
         "committed, plausible answer per random seed. The best-of-N generation mode described in "
         "Chapter 4 exploits exactly this property.")

    callout(doc, "The accuracy ceiling, stated honestly",
            "Because true surface colour is absent from the thermal signal rather than merely difficult "
            "to extract, no amount of additional training data, model capacity or compute can recover it. "
            "Scene structure is recoverable to a high standard; broad colour zones are recoverable "
            "statistically; exact object colour is not recoverable at all. This is a property of the "
            "physics, not a deficiency of the implementation, and the project's evaluation is framed "
            "accordingly throughout.", kind="warn")

    h2(doc, "1.4", "Motivation")

    para(doc,
         "Thermal sensing is deployed precisely in the conditions under which visible imaging fails. "
         "That is its purpose. But the resulting imagery is difficult for human operators to interpret "
         "quickly and reliably — a fact reflected in the training burden associated with thermal-equipped "
         "roles — and it is unusable, without adaptation, by the very large body of computer-vision "
         "models that have been trained on RGB photography.")

    para(doc, "The motivation for translation therefore has three distinct strands.")

    bullets(doc, [
        ("Operator interpretability.  ",
         "A human reviewing thermal footage must consciously decode a heat map into a mental model of a "
         "scene. Under time pressure, fatigue or stress this decoding is slow and error-prone. An RGB "
         "rendering is interpreted pre-attentively, the way ordinary vision is."),
        ("Downstream model compatibility.  ",
         "Detection, segmentation and recognition models are overwhelmingly trained on RGB data. "
         "Translating thermal input into the RGB domain allows this existing ecosystem to be applied "
         "without retraining every model on scarce, expensive thermal data."),
        ("Data augmentation and archival value.  ",
         "Translated imagery provides a route to enriching thermal datasets, and renders archived "
         "thermal recordings reviewable by personnel who were not present at capture."),
    ])

    h2(doc, "1.5", "Core Challenges")

    para(doc,
         "Four categories of difficulty shape every decision documented in this report. They are "
         "introduced here and developed fully in Chapter 15.")

    table(doc, 1, "The four challenge categories and where each is addressed.",
          ["Category", "Nature of the difficulty", "Addressed in"],
          [
              ["Physical", "Colour information is absent from the thermal signal; the inverse problem is ill-posed",
               "Ch. 1.3.1, Ch. 10.3"],
              ["Architectural", "ControlNet was designed for canny, depth and pose conditioning, not raw intensity",
               "Ch. 5.5, Ch. 15.4"],
              ["Computational", "Five stacked models must share 6 GB of VRAM", "Ch. 9.4, Ch. 15.1"],
              ["Methodological", "Diffusion loss is a weak proxy for output quality; a broken adapter passed unnoticed",
               "Ch. 8.4, Ch. 10.4"],
          ],
          widths=[3.0, 8.6, 3.8], font_size=9)

    h2(doc, "1.6", "Real-World Applications")

    para(doc,
         "The application domains below are not speculative. Each already deploys thermal sensing at "
         "scale, and each involves an operator or a downstream automated system that would benefit from "
         "an interpretable visible-light rendering.")

    figure(doc, "fig_1_3_applications", 1,
           "Application domains for thermal-to-visible translation across defence, transport, industrial, "
           "environmental and medical settings.")

    h3(doc, "1.6.1", "Defence, Security and Emergency Response")

    para(doc,
         "Night operations rely on thermal imaging for navigation and identification under zero ambient "
         "illumination. Search-and-rescue teams use it to locate casualties through smoke, foliage and "
         "structural debris, increasingly from unmanned aerial platforms surveying large areas quickly. "
         "Perimeter security systems use thermal detection to trigger alerts, but the resulting footage "
         "must frequently be reviewed by personnel — or presented as evidence — in a form that is "
         "intelligible without specialist training. Firefighting is perhaps the clearest case: crews "
         "navigate smoke-filled structures on thermal imagery alone, and any improvement in the speed "
         "with which that imagery can be interpreted has direct safety consequences.")

    h3(doc, "1.6.2", "Autonomous Systems and Transport")

    para(doc,
         "Autonomous vehicle perception stacks are built on sensor redundancy, because every individual "
         "sensing modality has conditions under which it degrades. Cameras are defeated by darkness, "
         "direct glare and heavy precipitation; LiDAR returns degrade in fog and heavy rain. Thermal "
         "sensing is largely immune to all of these and is particularly strong at detecting pedestrians "
         "and animals, which are warm against a cool background. Translating thermal into the RGB domain "
         "allows the existing, heavily-validated RGB perception stack to consume it directly. Unmanned "
         "aerial vehicles face the same constraint with the added pressure of a tight power and weight "
         "budget, which motivates the edge-deployment work identified in Chapter 17.")

    h3(doc, "1.6.3", "Industrial, Environmental and Medical")

    para(doc,
         "Industrial inspection uses thermography to localise electrical faults, failing bearings and "
         "insulation breakdown, where the diagnostic value lies in the temperature field but the "
         "reporting context requires a recognisable view of the equipment. Building diagnostics applies "
         "the same principle to thermal bridges and insulation defects in energy auditing. Wildlife "
         "monitoring uses thermal survey for nocturnal population census and anti-poaching patrol without "
         "disturbing animals with visible light. Medical thermography, used as an adjunct screening "
         "modality for perfusion and inflammation, presents clinicians with data whose interpretation "
         "benefits from anatomical context that a visible rendering supplies naturally.")

    h2(doc, "1.7", "Objectives and Scope")

    para(doc, "The project set out to achieve the following.")

    numbered(doc, [
        "Construct a verified, reproducible paired-image dataset pipeline capable of ingesting "
        "heterogeneous sources and emitting a single, uniform training manifest.",
        "Implement a training pipeline that fine-tunes ControlNet and a LoRA adapter jointly against a "
        "frozen Stable Diffusion v1.5 backbone within a 6 GB VRAM budget.",
        "Establish empirically whether ControlNet transfers to raw intensity conditioning, for which no "
        "published recipe exists.",
        "Evaluate the trained system, diagnose failures by controlled experiment rather than by "
        "retraining and hoping, and record the diagnosis whether or not it is flattering.",
        "Deploy the result as a served application with a documented API and a usable web interface, "
        "rather than terminating the work at a notebook.",
        "Produce a scaling roadmap from the grayscale prototype back to the harder thermal problem.",
    ])

    para(doc,
         "Two boundaries of scope should be stated plainly. First, no novel neural architecture is "
         "proposed; the contribution is integration, adaptation and diagnosis, and Chapter 13 is devoted "
         "to making that distinction precisely. Second, quantitative perceptual metrics — SSIM, PSNR and "
         "FID — were not implemented within the training loop. Their absence is a genuine methodological "
         "limitation, it is recorded as such in Chapter 15, and closing it is Step 5 of the roadmap in "
         "Chapter 16.")

    h2(doc, "1.8", "Organisation of the Report")

    table(doc, 1, "Structure of the report.",
          ["Chapters", "Content"],
          [
              ["2", "Theoretical background: CNNs through to ControlNet and LoRA, from first principles"],
              ["3 – 5", "Dataset construction, system architecture, and methodology"],
              ["6 – 9", "Training: Colab analysis, configuration, loss functions, results and resource use"],
              ["10 – 12", "Experimental results: Phase 0 and the LoRA diagnosis, Phase 1, and the HD dataset"],
              ["13 – 14", "Honest assessment of contribution, and comparison against alternative approaches"],
              ["15 – 17", "Engineering challenges, scaling roadmap, and future scope"],
              ["18 – 19", "Conclusion and references"],
          ],
          widths=[2.6, 12.8], font_size=9.5)

    h2(doc, "1.9", "Chapter Summary")

    para(doc,
         "Thermal and visible sensors measure different physical quantities by different mechanisms, and "
         "the information each captures is not fully recoverable from the other. Translation between them "
         "is therefore an ill-posed inverse problem in which surface colour is genuinely absent from the "
         "input rather than merely hard to extract. This dictates a generative rather than a regressive "
         "architecture, sets a ceiling on achievable colour accuracy that no engineering can lift, and "
         "frames the evaluation criteria used throughout the remainder of this report.")


# =============================================================================
# CHAPTER 2
# =============================================================================

def chapter_2(doc):
    h1(doc, "2", "Literature Review and Theoretical Background")

    para(doc,
         "This chapter develops, from first principles, each architectural family relevant to the "
         "problem. The intent is that a reader unfamiliar with generative modelling can follow the "
         "reasoning that led to the final design, and that a reader who is familiar can verify that the "
         "reasoning is sound. Each section states what the mechanism is, what problem it solves, and how "
         "— if at all — it is used in this project.")

    figure(doc, "fig_2_1_lineage", 2,
           "Chronological lineage of conditional image-translation architectures. Each family addresses "
           "a specific failure of its predecessor; the four shaded nodes are the components composed by "
           "this project.")

    h2(doc, "2.1", "Convolutional Neural Networks")

    para(doc,
         "A convolutional neural network processes images by sliding small learned filters across the "
         "input, computing a weighted sum at every spatial position. Three properties follow from this "
         "construction and explain why convolution dominates image processing. Parameter sharing means "
         "the same filter is reused at every location, so the parameter count is independent of image "
         "size. Translation equivariance means a feature detected in one part of the image is detected "
         "identically elsewhere. Local connectivity means each output depends only on a small "
         "neighbourhood, matching the spatial locality of natural image statistics. Stacking convolutional "
         "layers with downsampling produces a hierarchy in which early layers respond to edges and "
         "textures and deeper layers respond to object parts and whole objects.")

    para(doc,
         "The simplest conceivable approach to colourisation is a convolutional encoder–decoder trained "
         "to regress RGB values from a grayscale input under a pixel-wise loss. It is cheap, stable and "
         "easy to debug. It also fails, for the reason established in Section 1.3.1: minimising mean "
         "squared error against a multi-modal target distribution yields the conditional mean, which is "
         "a desaturated average of all plausible answers. This baseline is not used in the project, but "
         "it is the reference point against which every later architecture's contribution is measured.")

    h2(doc, "2.2", "Autoencoders and Latent Representations")

    para(doc,
         "An autoencoder is trained to reconstruct its own input through a deliberate bottleneck. The "
         "encoder compresses the input to a low-dimensional latent code; the decoder reconstructs from "
         "that code. Because the bottleneck cannot carry the full input, the network is forced to "
         "discover a compact representation that retains whatever is most reconstruction-relevant. A "
         "variational autoencoder adds a probabilistic constraint, regularising the latent distribution "
         "towards a standard normal so that the latent space is smooth and continuous — nearby codes "
         "decode to perceptually similar images, which makes the space suitable for generative traversal.")

    para(doc,
         "This is directly relevant, because Stable Diffusion's VAE is exactly such a component. It "
         "compresses a 512×512×3 image to a 64×64×4 latent, a 48-fold reduction in the number of values, "
         "and decodes back with modest perceptual loss. In this project it is used entirely as-is and "
         "held frozen: image compression is a domain-agnostic capability with no reason to be retrained "
         "for a colourisation task, and freezing it preserves the whole training budget for components "
         "that genuinely must change.")

    figure(doc, "fig_2_2_baselines", 2,
           "Block diagrams of the three classical translation baselines, annotated with the specific "
           "failure mode that motivated the next architecture in the lineage.")

    h2(doc, "2.3", "The U-Net")

    para(doc,
         "The U-Net addresses a specific defect of the plain encoder–decoder. Downsampling to a "
         "bottleneck necessarily discards high-frequency spatial detail, so the decoder cannot recover "
         "sharp boundaries even when it correctly infers what the content should be. The U-Net adds skip "
         "connections that pass feature maps directly from each encoder level to the corresponding "
         "decoder level, allowing fine spatial detail to bypass the bottleneck entirely while semantic "
         "information flows through it.")

    para(doc,
         "The architecture is central to this project for two reasons. First, it is the denoising "
         "backbone of Stable Diffusion itself: the network that predicts noise at each diffusion step is "
         "a U-Net variant with attention layers interleaved. Second, ControlNet's mechanism is defined "
         "in terms of the U-Net's skip structure — it injects residuals into precisely those skip "
         "pathways, as detailed in Section 5.2.")

    h2(doc, "2.4", "Generative Adversarial Networks")

    para(doc,
         "A GAN trains two networks in opposition. The generator maps noise, optionally with "
         "conditioning, to a synthetic image. The discriminator attempts to distinguish synthetic images "
         "from real ones. Each is trained against the other: the generator improves by fooling the "
         "discriminator, the discriminator improves by catching the generator. At equilibrium the "
         "generator's output distribution matches the data distribution.")

    para(doc,
         "The decisive advantage over pixel-wise regression is that the adversarial loss does not reward "
         "hedging. An averaged, blurry output is trivially identifiable as synthetic, so the "
         "discriminator penalises it and the generator is driven towards committed, sharp, realistic "
         "output. The decisive disadvantage is training dynamics. The two-player optimisation has no "
         "guarantee of convergence: mode collapse, in which the generator finds a small set of outputs "
         "that reliably fool the discriminator and stops exploring, and oscillation, in which neither "
         "network stabilises, are common failure modes requiring careful loss balancing and often "
         "considerable trial and error.")

    h2(doc, "2.5", "Pix2Pix")

    para(doc,
         "Pix2Pix is the canonical conditional GAN for paired image-to-image translation, and is the "
         "closest classical analogue to this project's task. Its generator is a U-Net; its discriminator "
         "is a PatchGAN that classifies overlapping patches rather than the whole image, concentrating "
         "the adversarial signal on local texture realism. It combines the adversarial loss with an L1 "
         "reconstruction term: the L1 term anchors the output to the correct global structure, while "
         "the adversarial term supplies the sharp high-frequency detail L1 alone would blur away.")

    para(doc,
         "Pix2Pix has an established track record on colourisation and has been applied to thermal-to-"
         "visible synthesis specifically. It was seriously considered and rejected for three reasons. It "
         "requires precisely aligned pairs, which conflicts directly with the parallax problem inherent "
         "to genuine dual-sensor thermal capture. Its training is unstable in the manner described above. "
         "And, most decisively, it carries no pretrained visual prior — every notion of what a natural "
         "image looks like must be learned from the project's own dataset of hundreds to low thousands "
         "of images, which is one to two orders of magnitude short of what the approach requires.")

    h2(doc, "2.6", "CycleGAN")

    para(doc,
         "CycleGAN removes the paired-data requirement. It trains two generators, one in each direction, "
         "and imposes a cycle-consistency constraint: translating an image to the other domain and back "
         "should reproduce the original. This permits training on unpaired collections — a set of "
         "thermal images and an unrelated set of RGB images — which is attractive given how difficult "
         "genuinely aligned cross-spectral pairs are to obtain.")

    para(doc,
         "The price is weaker structural guarantees. Cycle consistency constrains the composition of the "
         "two mappings but does not directly constrain either one to preserve content, and CycleGAN is "
         "documented to hallucinate structure and leak texture between domains. For an application in "
         "which an operator may act on what the image shows, a model that can invent plausible scene "
         "content is a serious liability. It also inherits GAN training instability and, again, provides "
         "no pretrained prior.")

    h2(doc, "2.7", "Diffusion Models")

    para(doc,
         "Denoising diffusion models take an entirely different approach to generation, and their "
         "training is markedly more stable than adversarial methods because it involves a single network "
         "minimising a single well-behaved regression objective.")

    para(doc,
         "The method defines a fixed forward process that gradually destroys an image by adding Gaussian "
         "noise over many timesteps until nothing but noise remains. This process is fixed, requires no "
         "learning, and has a convenient closed form: the noisy image at any timestep t can be sampled "
         "directly from the original without simulating the intermediate steps. The model learns the "
         "reverse process. At each step it is given a noisy image and the timestep, and asked to predict "
         "the noise component. Generation then starts from pure noise and iteratively subtracts predicted "
         "noise until an image emerges.")

    figure(doc, "fig_2_3_diffusion_process", 2,
           "The forward corruption process and the learned reverse process. Note the caveat regarding "
           "the interpretability of the training loss, which becomes important in Chapters 8 and 10.")

    para(doc,
         "Two properties make diffusion particularly well suited to this project. It is natively "
         "multi-modal: because generation begins from a random seed, sampling repeatedly from the same "
         "conditioning input yields genuinely different, individually plausible outputs — exactly the "
         "behaviour required by the one-to-many problem of Section 1.3.1. And its training objective is "
         "a plain regression, avoiding the adversarial instability that makes GAN training a matter of "
         "careful supervision.")

    h2(doc, "2.8", "Latent Diffusion and Stable Diffusion")

    para(doc,
         "The obstacle to applying diffusion directly is cost. Generation requires tens of forward passes "
         "through the network, each operating on a full-resolution image tensor. Latent diffusion "
         "resolves this by relocating the entire process into the compressed latent space of a "
         "pretrained autoencoder. Images are encoded once to a 64×64×4 latent, the full iterative "
         "diffusion process runs there, and a single decode returns to pixels at the end.")

    figure(doc, "fig_2_4_latent_diffusion", 2,
           "Pixel-space against latent-space diffusion. Operating on a 48-fold smaller tensor is what "
           "brings 512×512 diffusion within reach of a 6 GB consumer GPU.")

    para(doc,
         "Stable Diffusion v1.5 is a latent diffusion model comprising three components: the frozen VAE "
         "described above, a CLIP ViT-L/14 text encoder that converts a prompt into 77 token embeddings "
         "of dimension 768, and an 860-million-parameter U-Net denoiser that consumes the text "
         "embeddings through cross-attention. It was selected for this project on three grounds. Its "
         "UNet encodes a broad visual prior learned from a training corpus far larger than this project "
         "could ever assemble. At roughly 860 million parameters it is small enough to run in fp16 on a "
         "6 GB laptop GPU, unlike later and larger backbones. And it has the most mature ControlNet and "
         "LoRA tooling ecosystem of any diffusion backbone, which materially reduces implementation risk.")

    h2(doc, "2.9", "ControlNet")

    para(doc,
         "Text-to-image diffusion offers no mechanism for enforcing an exact spatial layout. A prompt "
         "can request a car on a road; it cannot specify that the car occupy particular pixels. For "
         "image translation this is disqualifying — the output must match the input's geometry precisely.")

    para(doc,
         "ControlNet supplies that mechanism without damaging the pretrained backbone. It takes a "
         "trainable copy of the U-Net's encoder blocks, feeds it the conditioning image, and injects the "
         "resulting feature maps back into the frozen U-Net's skip connections as additive residuals. "
         "The critical design detail is that the convolutions producing these residuals are initialised "
         "to zero. At the first training step the injection therefore contributes exactly nothing, and "
         "the system behaves as an unmodified Stable Diffusion. The control signal grows in only insofar "
         "as it earns a reduction in loss, which is why ControlNet fine-tuning cannot catastrophically "
         "damage the backbone it attaches to. The mechanism is examined in detail in Section 5.2.")

    para(doc,
         "Published ControlNet variants are trained for canny edges, depth maps, human pose, semantic "
         "segmentation and normal maps. Conditioning on raw grayscale or thermal intensity, as this "
         "project does, is not among them, and Section 5.5 addresses why that adaptation is neither "
         "obvious nor guaranteed to work.")

    h2(doc, "2.10", "Low-Rank Adaptation and Parameter-Efficient Fine-Tuning")

    para(doc,
         "Fully fine-tuning an 860-million-parameter U-Net requires storing gradients and optimiser "
         "state for every weight. Under AdamW this amounts to roughly twelve bytes per parameter beyond "
         "the weights themselves, which places full fine-tuning far outside a 6 GB budget.")

    para(doc,
         "Low-Rank Adaptation proceeds from the observation that the weight update required to adapt a "
         "large pretrained model to a narrow new task tends to have low intrinsic rank. Rather than "
         "learning a dense update to a weight matrix W, LoRA freezes W entirely and learns two small "
         "matrices B and A whose product approximates the update. The adapted layer computes h = Wx + "
         "(α/r)·BAx, where r is the chosen rank and α a scaling constant. Only B and A receive gradients.")

    figure(doc, "fig_2_5_lora_concept", 2,
           "Low-rank adaptation compared with full fine-tuning, annotated with the configuration actually "
           "deployed in this project.")

    para(doc,
         "The saving is substantial. For a 768×768 projection at rank 8, the adapter holds 12,288 "
         "parameters against 589,824 for the full matrix — a reduction of about 98 percent. In this "
         "project the adapter occupies 6.2 MB on disk against a 3.4 GB UNet. At inference the product BA "
         "can be merged into W, after which the adapted model has identical structure and cost to the "
         "original.")

    para(doc,
         "PEFT, the HuggingFace library implementing LoRA and related methods, is used here. Chapter 10 "
         "records that a specific interaction between PEFT and reentrant gradient checkpointing remains "
         "one of two open hypotheses for the adapter failure diagnosed in this project.")

    h2(doc, "2.11", "Thermal-to-Visible Translation in the Literature")

    para(doc,
         "Cross-spectral translation is an active research area. GAN-based thermal-to-visible synthesis "
         "has been studied using conditional architectures derived from Pix2Pix and CycleGAN, "
         "establishing that neural networks can learn a usable mapping between heat signatures and "
         "visible appearance. A parallel literature on cross-spectral image registration addresses the "
         "alignment problem using feature detectors that operate across spectra, or mutual-information "
         "objectives; this remains the acknowledged bottleneck for genuine dual-sensor capture and "
         "directly informs Step 6 of the roadmap in Chapter 16. A third strand, guided colourisation, "
         "descends from Zhang and colleagues' deep colourisation work and extends it to accept an "
         "auxiliary modality as a hint — which is precisely the conditioned-diffusion formulation this "
         "project adopts.")

    para(doc,
         "The two-channel conditioning proposal set out in Chapter 16 sits within this third strand: "
         "supplying a visible or near-infrared grayscale image for sharp structure alongside a thermal "
         "image for physical semantics constrains the generation on both axes simultaneously, rather "
         "than accepting the one-to-many ambiguity as a fixed ceiling.")

    h2(doc, "2.12", "Chapter Summary")

    para(doc,
         "Each architectural family in the lineage addresses a specific failure of its predecessor: "
         "adversarial training defeats the blur of pixel-wise regression, skip connections preserve the "
         "detail a bottleneck destroys, diffusion replaces adversarial instability with a stable "
         "regression objective, latent diffusion makes that objective affordable, ControlNet restores "
         "spatial control, and LoRA makes adaptation fit in memory. The combination selected here is the "
         "only one in the survey that simultaneously offers generative multi-modality, a strong "
         "pretrained prior, and single-consumer-GPU feasibility. Chapter 14 revisits this comparison "
         "quantitatively.")


# =============================================================================
# CHAPTER 3
# =============================================================================

def chapter_3(doc):
    h1(doc, "3", "Dataset Design and Preparation")

    para(doc,
         "This chapter documents every dataset used, the pipeline that produced them, and the "
         "verification that establishes they are correct. Dataset construction consumed a disproportionate "
         "share of the project's effort, which is typical of applied machine learning and is reported "
         "here rather than compressed into a sentence.")

    h2(doc, "3.1", "Overview of Dataset Classes")

    para(doc,
         "Four dataset classes exist, each produced by a dedicated preparation script but funnelled into "
         "a single shared manifest schema so that the training code never needs to know which source a "
         "given pair originated from. Counts below were extracted directly from the JSONL manifests.")

    table(doc, 3, "Dataset classes as recorded in the project manifests.",
          ["Class", "Pairs", "Train", "Val", "Native resolution", "Source format", "Manifest"],
          [
              ["Cars", "200", "180", "20", "~512 × 512", ".bmp", "dataset_manifest"],
              ["Flowers", "200", "180", "20", "128 × 128", ".png", "dataset_manifest"],
              ["Desert", "401", "361", "40", "~1024 × 768", ".jpg", "dataset_manifest"],
              ["**HD_Desert**", "**144**", "**130**", "**14**", "**~4060 × 3045**", "**.jpg**", "**hd_desert_manifest**"],
              ["**Total**", "**945**", "**851**", "**94**", "—", "—", "—"],
          ],
          widths=[2.6, 1.5, 1.5, 1.2, 3.0, 2.0, 3.4], font_size=8.8)

    figure(doc, "fig_3_1_class_sizes", 3,
           "Verified pair counts per dataset class. The multi-class manifest holds 801 pairs; the HD "
           "desert fine-tune manifest is deliberately kept separate and holds 144.", width_cm=13.4)

    para(doc,
         "The Desert class is the largest at 401 pairs and dominates the multi-class manifest. This is "
         "precisely why the class-balanced validation sampling described in Section 3.9 matters: naive "
         "sampling would show Desert images almost exclusively in every validation grid.")

    h2(doc, "3.2", "The Cars and Flowers Classes")

    para(doc,
         "These are the original grayscale-pipeline classes, processed by scripts/prepare_dataset.py. "
         "Both are handled identically apart from file extension and caption. For each class the script "
         "enumerates the grayscale and colour directories, intersects them by filename stem, and reports "
         "any file present in one directory but not the other. Unmatched files are reported rather than "
         "silently dropped, which is a deliberate choice: a silent drop conceals an upstream data "
         "problem, whereas a report surfaces it.")

    para(doc,
         "Channel handling differs between the two images in a pair, and the distinction is load-bearing. "
         "The conditioning image is converted to mode L and then back to RGB. The first conversion "
         "collapses whatever channels the source has into true single-channel luminance; the second "
         "replicates that luminance across three identical channels, because ControlNet expects a "
         "three-channel input tensor. Simply loading a nominally-grey RGB file would risk carrying "
         "residual per-channel variation into what is supposed to be a pure intensity signal. The target "
         "image is converted to RGB only, stripping any alpha channel while preserving full colour.")

    para(doc,
         "The Flowers class is a deliberate stress case. At a native 128×128 it must be upscaled "
         "four-fold to reach the 512×512 training resolution. The preparation script therefore emits a "
         "side-by-side preview grid of upscaled flower pairs specifically so that edge quality can be "
         "inspected visually before committing to a training run.")

    h2(doc, "3.3", "The Desert Class")

    para(doc,
         "The Desert class is captioned heuristically from each image's own colour statistics, using "
         "prepare_controlnet_dataset.py. No captioning model is wired into this project, so captions are "
         "derived programmatically. Each image is downsampled to 128×128 and converted to HSV. The frame "
         "is split at 40 percent height into a sky region and a ground region, and mean hue, saturation "
         "and value are computed for each. These statistics are then bucketed into three descriptors: "
         "sky condition (clear, hazy, overcast, dawn or dusk), lighting (harsh midday, golden hour, blue "
         "hour or soft diffuse), and sand colour (red, pale, ochre or golden). The descriptors are "
         "assembled into a caption.")

    code_block(doc,
               'def _is_warm_hue(h):            # PIL HSV hue is 0-255\n'
               '    return h < 32 or h > 233    # red/orange/yellow band\n\n'
               'if _is_warm_hue(sky_h) and sky_v < 170:\n'
               '    sky_condition = "dusk" if sky_v < 110 else "dawn"\n'
               'elif sky_s < 30 and sky_v > 150:\n'
               '    sky_condition = "clear"\n'
               '...\n'
               '# -> "a color photo of a desert landscape, golden sand dunes,\n'
               '#     clear sky, harsh midday lighting, photorealistic"')

    para(doc,
         "This is a pragmatic substitute for a captioning model, not an equivalent to one. It is fully "
         "deterministic and reproducible, and it produces captions that are correlated with actual image "
         "content rather than constant across the dataset — which matters, because a constant caption "
         "would give the text encoder no useful signal to condition on. Its limitation is that it "
         "describes only global colour statistics and cannot describe scene content. Replacing it with a "
         "learned captioner is listed in Chapter 17.")

    h2(doc, "3.4", "The HD_Desert Class")

    para(doc,
         "HD_Desert is the newest and highest-quality class: 144 colour and grayscale pairs at a native "
         "resolution of approximately 4060 × 3045, or roughly 12 megapixels. Chapter 12 covers this "
         "dataset and the work surrounding it in full. Its significance for dataset design is the "
         "resolution headroom it provides.")

    figure(doc, "fig_3_3_resolution", 3,
           "Native source resolution by class on a logarithmic scale. Classes below the dashed line are "
           "upsampled to reach the training resolution; HD_Desert is downsampled, which preserves genuine "
           "detail rather than interpolating it.", width_cm=13.4)

    para(doc,
         "The distinction the figure captures is important and easy to overlook. When a 128×128 flower is "
         "resized to 512×512, no new detail is created — the interpolation invents smooth transitions "
         "between existing pixels. When a 12-megapixel photograph is downsampled to 512×512, every output "
         "pixel is an average over many genuine input samples, which suppresses noise and preserves real "
         "high-frequency structure. Training targets derived from the HD class are therefore materially "
         "sharper, and the class provides headroom for training at higher resolutions later without "
         "re-collecting data.")

    h2(doc, "3.5", "The Pairing Pipeline")

    para(doc,
         "prepare_paired_dataset.py converts a raw folder of colour photographs into a verified paired "
         "set. Its stages are shown in Figure 3.4 and described below.")

    figure(doc, "fig_3_4_prep_pipeline", 3,
           "The dataset preparation and verification pipeline. Four heterogeneous sources are normalised "
           "behind a single manifest schema that the trainer consumes without special-casing.")

    h3(doc, "3.5.1", "Content-Hash Deduplication")

    para(doc,
         "Duplicates are identified by streaming SHA-256 over the raw file bytes, reading in one-megabyte "
         "blocks so that very large files never need to be held in memory in full. Where duplicates are "
         "found, the file with the tidier name is retained — shorter names first, then alphabetical. "
         "This detail exists because plain sorted order gets the choice backwards: a space sorts before "
         "a period, so “photo - Copy.jpg” would be preferred over “photo.jpg”.")

    h3(doc, "3.5.2", "Two-Pass Sequential Rename")

    para(doc,
         "Files are renamed to a zero-padded sequence. The rename is performed in two passes: every file "
         "is first moved to a staging name that cannot collide with any final name, and only then moved "
         "to its final name.")

    callout(doc, "Why a single-pass rename is unsafe",
            "Renaming files directly into a sequential range can destroy data. If the seventh file to be "
            "processed is destined to become 0007.jpg, but a file already named 0007.jpg is still waiting "
            "to be processed, the rename silently overwrites it. Staging every file under a "
            "guaranteed-free temporary name first makes every final name free by construction. This is a "
            "small amount of extra code that eliminates an entire class of silent data loss.",
            kind="info")

    h3(doc, "3.5.3", "Grayscale Twin Generation")

    para(doc,
         "The grayscale counterpart is produced with Pillow's conversion to mode L, which applies the "
         "ITU-R 601-2 luma transform — a fixed weighted sum of the RGB channels reflecting human "
         "luminance sensitivity. This is per-pixel and involves no resampling, so resolution and aspect "
         "ratio are preserved exactly by construction.")

    para(doc,
         "Two details matter. EXIF orientation is baked in before conversion using exif_transpose, "
         "because a source carrying a rotation flag and a grayscale twin that does not would silently "
         "disagree on orientation and break the pairing. And re-encoding is lossless wherever the format "
         "permits: PNG at maximum compression, WebP in lossless mode, TIFF with LZW. JPEG cannot be "
         "rewritten losslessly through a decode-encode cycle, so it is written at quality 100 with chroma "
         "subsampling disabled, which is the highest-fidelity setting available.")

    h2(doc, "3.6", "Verification")

    para(doc,
         "A verification pass runs after every preparation run and is the reason the dataset can be "
         "trusted. It confirms that the colour and grayscale directories contain exactly the same "
         "filenames, reporting any file present in one but not the other, and it opens every pair to "
         "confirm identical pixel dimensions — comparing against the EXIF-transposed size of the colour "
         "original so that an orientation flag cannot produce a false mismatch. For the HD dataset this "
         "pass confirmed all 144 pairs matched with identical resolutions.")

    h2(doc, "3.7", "The Manifest Schema")

    para(doc,
         "All four classes converge on a single JSON Lines manifest with one object per pair. This is the "
         "interface between data preparation and training, and holding it stable is what allows four "
         "heterogeneous sources to be consumed by one trainer without special cases.")

    code_block(doc,
               '{"conditioning_image": "dataset/processed/HD_Desert/conditioning/0001.png",\n'
               ' "image":              "dataset/processed/HD_Desert/target/0001.png",\n'
               ' "caption":            "a color photo of a desert landscape, golden sand\n'
               '                        dunes, clear sky, harsh midday lighting, photorealistic",\n'
               ' "class":              "HD_Desert",\n'
               ' "stem":               "0001",\n'
               ' "split":              "train"}')

    table(doc, 3, "Manifest field definitions.",
          ["Field", "Purpose"],
          [
              ["conditioning_image", "Path to the 512 × 512 grayscale image fed to ControlNet"],
              ["image", "Path to the 512 × 512 colour target encoded by the VAE"],
              ["caption", "Text prompt supplied to the CLIP text encoder"],
              ["class", "Source class; used for class-balanced validation sampling"],
              ["stem", "Original filename stem, retained for traceability back to source"],
              ["split", "Either train or val; assigned by a seeded stratified split"],
          ],
          widths=[4.2, 11.2], font_size=9)

    para(doc,
         "Paths are stored relative to the project root with forward slashes. This is what allows a "
         "manifest generated on a Windows workstation to be consumed unmodified inside a Colab Linux "
         "session, and it is applied by an explicit helper rather than left to chance.")

    h2(doc, "3.8", "Preprocessing and Normalisation")

    para(doc,
         "Both images in a pair receive an identical spatial transform: a centre crop to square, "
         "avoiding the aspect distortion that a direct resize would introduce, followed by a LANCZOS "
         "resize to 512×512. Applying the same crop window and the same resampling filter to both images "
         "is what guarantees they remain pixel-aligned afterwards — alignment is established by "
         "construction rather than measured after the fact.")

    para(doc,
         "The two images are then normalised to different ranges, and confusing them is a silent-failure "
         "hazard significant enough to warrant its own figure.")

    figure(doc, "fig_3_5_normalisation", 3,
           "The two normalisation ranges. ControlNet conditioning is scaled to [0, 1]; the VAE target is "
           "scaled to [-1, 1]. Interchanging them raises no error and degrades quality silently.",
           width_cm=15.0)

    para(doc,
         "The conditioning image is divided by 255 to reach [0, 1], the range ControlNet's conditioning "
         "embedding expects. The target image is divided by 127.5 and offset by −1 to reach [-1, 1], the "
         "range the VAE encoder was trained on. Getting this wrong raises no exception; the model trains, "
         "the loss curve looks entirely normal, and output quality degrades for reasons that are not "
         "visible anywhere in the instrumentation. It is checked explicitly in both training scripts.")

    h2(doc, "3.9", "Train and Validation Split")

    para(doc,
         "The split is 90 percent training and 10 percent validation, stratified by class and seeded "
         "with a fixed value of 42. Stratification matters because the classes differ in size by a "
         "factor of three; an unstratified split could easily under-represent or entirely omit a "
         "smaller class from validation. Seeding matters because it makes the split reproducible across "
         "runs, so that two training runs are genuinely comparable rather than differing by an "
         "uncontrolled variable.")

    figure(doc, "fig_3_2_split", 3,
           "The seeded, stratified 90/10 split. Each class contributes validation samples in proportion "
           "to its size.", width_cm=13.4)

    para(doc,
         "A related detail appears in the training script rather than the preparation script. Validation "
         "samples are drawn round-robin across classes rather than by taking the first N entries. Taking "
         "the first N would show only Cars, the first class in the manifest, and would hide Flowers and "
         "Desert from every validation grid produced during the entire run — an instrumentation failure "
         "that would be very difficult to notice after the fact.")

    h2(doc, "3.10", "Chapter Summary")

    para(doc,
         "Four classes totalling 945 verified pairs were prepared through a pipeline that deduplicates by "
         "content hash, renames without risk of collision, generates grayscale twins losslessly where the "
         "format allows, and verifies one-to-one correspondence and resolution agreement before any "
         "training begins. All four converge on one manifest schema with portable relative paths, which "
         "is the mechanism by which the trainer remains agnostic to data provenance — and, as Chapter 16 "
         "notes, the mechanism by which the eventual return to thermal data requires no code changes at "
         "all.")


# =============================================================================
# CHAPTER 4
# =============================================================================

def chapter_4(doc):
    h1(doc, "4", "System Architecture")

    para(doc,
         "This chapter describes the system as a whole: the offline path that produces a trained "
         "checkpoint, the online path that serves it, and the interfaces between them.")

    h2(doc, "4.1", "Design Principles")

    para(doc, "Four principles governed the architecture and explain most of its structure.")

    bullets(doc, [
        ("Uniform data interface.  ",
         "Every dataset class terminates at one manifest schema. The trainer accepts a manifest path and "
         "nothing else, which is what allows a new data source to be introduced with no change to "
         "training code."),
        ("Independently resumable components.  ",
         "ControlNet and the LoRA adapter are checkpointed separately and can be resumed independently. "
         "This is not incidental; it is what permitted a known-bad adapter to be excluded from "
         "subsequent fine-tunes without discarding a serviceable ControlNet."),
        ("Fail loudly, not silently.  ",
         "Unmatched file pairs are reported. Missing model weights are detected by checking for actual "
         "weight files rather than the presence of configuration files. The API refuses requests while "
         "the model is loading rather than serving degraded output."),
        ("Portability by construction.  ",
         "Relative paths, seeded splits and explicit device handling mean the same artefacts run on a "
         "Windows laptop and a Colab Linux virtual machine without modification."),
    ])

    h2(doc, "4.2", "End-to-End Pipeline")

    para(doc,
         "Figure 4.1 presents the complete system. The offline and online paths meet at a single "
         "artefact: the checkpoint directory containing a ControlNet and a LoRA subdirectory.")

    figure(doc, "fig_4_1_system_architecture", 4,
           "End-to-end system architecture from raw dataset through to served output, annotated with the "
           "responsible source file at each stage.", width_cm=13.0)

    h2(doc, "4.3", "Repository Organisation")

    table(doc, 4, "Principal components of the repository.",
          ["Path", "Role"],
          [
              ["scripts/prepare_dataset.py", "Cars and Flowers preparation; manifest generation"],
              ["scripts/prepare_hd_desert_dataset.py", "HD desert preparation; standalone manifest"],
              ["prepare_paired_dataset.py", "Colour-to-grayscale pairing, dedup, rename, verification"],
              ["scripts/train.py", "ControlNet + LoRA training loop (the primary trainer)"],
              ["scripts/train_controlnet_only.py", "ControlNet-only fine-tune with LoRA fully disabled"],
              ["scripts/infer.py", "Checkpoint reconstruction, LoRA merge, comparison-grid generation"],
              ["scripts/optimized_inference.py", "Memory-safe CLI with live VRAM diagnostics"],
              ["backend/main.py", "FastAPI entrypoint, CORS, async startup"],
              ["backend/config.py", "Central configuration, including the USE_LORA switch"],
              ["backend/pipeline/loader.py", "Pipeline construction with multi-stage fallback"],
              ["backend/pipeline/inference.py", "Generation, best-of-N selection, postprocessing"],
              ["frontend/", "Single-page web interface"],
          ],
          widths=[6.4, 9.0], font_size=8.8)

    h2(doc, "4.4", "The Backend Service")

    para(doc,
         "The backend is a FastAPI application served by Uvicorn with a single worker, because GPU "
         "access is not thread-safe and multiple workers would contend for the same device.")

    table(doc, 4, "API surface.",
          ["Endpoint", "Method", "Behaviour"],
          [
              ["/", "GET", "Server metadata"],
              ["/api/health", "GET", "Pipeline readiness; reports loading until the model is resident"],
              ["/api/generate", "POST", "Accepts an image, returns generated PNG; 503 while loading"],
              ["/docs", "GET", "Interactive OpenAPI documentation"],
              ["/outputs/<file>", "GET", "Retrieval of previously generated images"],
          ],
          widths=[4.2, 2.0, 9.2], font_size=9)

    h3(doc, "4.4.1", "Asynchronous Loading and Health Gating")

    para(doc,
         "Constructing the pipeline takes roughly 60 to 90 seconds. Doing this synchronously at startup "
         "would leave the server refusing TCP connections for that entire period, which is "
         "indistinguishable from a crash to any client or orchestrator. Instead the pipeline is "
         "constructed on a background thread while the server begins accepting connections immediately. "
         "During loading, /api/health reports a loading status and /api/generate returns 503 Service "
         "Unavailable. The server is therefore always truthful about its state: it never pretends to be "
         "ready, and it never appears dead while it is merely busy.")

    h3(doc, "4.4.2", "Generation Parameters and Best-of-N")

    table(doc, 4, "Production inference defaults, from backend/config.py.",
          ["Parameter", "Value", "Rationale"],
          [
              ["guidance_scale", "7.5", "Standard CFG; above roughly 10 induces hallucination artifacts"],
              ["num_inference_steps", "50", "Quality/latency sweet spot; 30 is faster, beyond 80 gains little"],
              ["controlnet_conditioning_scale", "0.9", "Near-hard structural lock with slight generative latitude"],
              ["seed", "-1 (random)", "Production default, so repeat requests yield genuine variety"],
              ["USE_LORA", "**False**", "**Adapter disabled following the diagnosis in Chapter 10**"],
              ["dtype", "fp16", "Required to fit the 6 GB budget"],
              ["Max upload", "50 MB", "PNG, JPEG, BMP, TIFF and WebP accepted"],
          ],
          widths=[4.6, 2.6, 8.2], font_size=8.8)

    para(doc,
         "The best-of-N mode exploits the generative multi-modality established in Section 1.3.1. It "
         "generates N candidates from different seeds and returns the sharpest, ranked by the variance "
         "of the Laplacian — a standard, cheap focus measure that responds to the density of "
         "high-frequency edge content. The cost is a linear increase in latency, as quantified in "
         "Chapter 9.")

    h2(doc, "4.5", "The Frontend")

    para(doc,
         "The frontend is a dependency-free single-page application in plain HTML, CSS and JavaScript. It "
         "provides drag-and-drop upload, exposes the generation parameters above, polls the health "
         "endpoint every thirty seconds to display an online or offline indicator, and presents results "
         "through a before-and-after comparison slider with a full-size lightbox. Every generation "
         "response carries metadata headers — the seed used, step count, guidance scale, elapsed time and "
         "a request identifier — which makes any individual output reproducible after the fact.")

    h2(doc, "4.6", "Runtime Request Lifecycle")

    figure(doc, "fig_4_2_runtime_sequence", 4,
           "Lifecycle of a single generation request across the browser, API, pipeline and GPU.",
           width_cm=15.2)

    h2(doc, "4.7", "Chapter Summary")

    para(doc,
         "The architecture separates an offline training path from an online serving path, joined at a "
         "single checkpoint artefact. Its recurring theme is explicit handling of partial and failed "
         "states: health gating during load, weight-file detection rather than config-file detection, "
         "reported rather than silent pair mismatches, and a configuration switch that keeps a "
         "diagnosed-harmful component disabled in production while leaving it available for A/B testing "
         "against a retrained replacement.")


# =============================================================================
# CHAPTER 5
# =============================================================================

def chapter_5(doc):
    h1(doc, "5", "Methodology")

    para(doc,
         "This chapter specifies how the three model components are combined, what is trained and what "
         "is frozen, and why the conditioning adaptation at the centre of the project is not a "
         "configuration change but a genuine, empirically-validated extension of ControlNet's intended "
         "use.")

    h2(doc, "5.1", "Component Composition")

    figure(doc, "fig_5_1_sd_architecture", 5,
           "Complete component map. Solid outlines denote frozen pretrained weights; accent outlines "
           "denote components trained in this project.")

    para(doc,
         "Three input branches converge on the U-Net. The text branch encodes the caption through the "
         "frozen CLIP text encoder into 77 embeddings of dimension 768, consumed by the U-Net through "
         "cross-attention. The image branch, active only during training, encodes the colour target "
         "through the frozen VAE into a 64×64×4 latent, which is noised to form the denoising target. "
         "The conditioning branch passes the grayscale or thermal input through the trainable ControlNet, "
         "producing thirteen residual tensors injected into the U-Net's skip pathways.")

    h2(doc, "5.2", "Stable Diffusion v1.5")

    table(doc, 5, "Stable Diffusion v1.5 component specifications.",
          ["Component", "Architecture", "Parameters", "Status here"],
          [
              ["VAE", "Convolutional encoder–decoder, 8× spatial downsample", "~34 M", "**Frozen**"],
              ["Text encoder", "CLIP ViT-L/14, 77-token context, 768-dim", "~123 M", "**Frozen**"],
              ["UNet", "U-Net with cross-attention, 4 resolution levels", "~860 M", "**Frozen (LoRA-adapted)**"],
              ["Noise scheduler", "DDPM, 1000 timesteps (training)", "—", "Fixed"],
              ["Sampler", "UniPC multistep (inference)", "—", "Fixed"],
          ],
          widths=[3.2, 6.6, 2.4, 3.2], font_size=8.8)

    para(doc,
         "The U-Net's block output channels are 320, 640, 1280 and 1280 across four levels, with two "
         "layers per block, eight attention heads and a cross-attention dimension of 768 matching the "
         "text encoder. These values are recorded here because ControlNet's trainable copy mirrors them "
         "exactly, as confirmed by the ControlNet configuration files saved with the project's "
         "checkpoints.")

    h2(doc, "5.3", "ControlNet")

    para(doc,
         "ControlNet's mechanism is worth setting out precisely, because the project's central adaptation "
         "depends on understanding what it actually does structurally.")

    figure(doc, "fig_5_2_controlnet_injection", 5,
           "ControlNet residual injection. A trainable copy of the U-Net encoder produces thirteen "
           "residual tensors, each passed through a zero-initialised convolution before being added into "
           "the frozen U-Net's skip path.")

    para(doc,
         "The conditioning image first passes through a small embedding network of four convolutions "
         "that maps it from image resolution into the latent spatial resolution. It then flows through a "
         "trainable copy of the U-Net's four downsampling blocks and mid block, weights initialised from "
         "the pretrained U-Net. The output of each block passes through a 1×1 convolution initialised "
         "entirely to zero, and the result is added into the corresponding skip connection of the frozen "
         "U-Net.")

    callout(doc, "Why zero initialisation is the essential design detail",
            "At the first training step, every zero convolution outputs exactly zero. The injection "
            "therefore contributes nothing and the system behaves as an unmodified Stable Diffusion. The "
            "control signal can only grow as gradient descent finds that growing it reduces loss. This "
            "means fine-tuning cannot begin by corrupting the pretrained backbone with random noise from "
            "an untrained side network — a failure mode that would otherwise make training from a "
            "pretrained model actively worse than training from scratch.", kind="info")

    para(doc,
         "The checkpoint configuration records conditioning_channels as 3 and a conditioning embedding "
         "with output channels 16, 32, 96 and 256. The three-channel input is why the grayscale "
         "conditioning image is replicated across three identical channels during preparation, as "
         "described in Section 3.2.")

    h2(doc, "5.4", "Low-Rank Adaptation as Configured")

    figure(doc, "fig_5_3_lora_placement", 5,
           "LoRA adapter placement within a U-Net attention block, showing which projections are "
           "targeted in the deployed configuration and which were additionally targeted in Phase 0.",
           width_cm=15.2)

    para(doc,
         "The deployed adapter configuration was read directly from the saved adapter_config.json and is "
         "reproduced below alongside the Phase 0 configuration for comparison.")

    table(doc, 5, "LoRA configurations across the two phases, from the saved adapter files.",
          ["Setting", "Phase 0 (thermal)", "Deployed (grayscale)", "Effect of the change"],
          [
              ["Rank r", "16", "**8**", "Halves adapter capacity; less room to overfit or destabilise"],
              ["Alpha α", "32", "**8**", "α = r is the numerically stable convention"],
              ["Dropout", "0.1", "**0.0**", "Removes a stochastic term during adaptation"],
              ["Target modules", "attention + feed-forward", "**attention only**", "Narrower, more conservative adaptation surface"],
              ["Initialisation", "gaussian", "gaussian", "Unchanged"],
              ["Adapter size", "25.9 MB", "**6.2 MB**", "Roughly a fourfold reduction"],
          ],
          widths=[3.0, 3.4, 3.6, 5.4], font_size=8.6)

    para(doc,
         "The targeted projections in the deployed configuration are to_q, to_k, to_v and to_out.0 — the "
         "four attention projections. These are chosen because attention governs what the model attends "
         "to and how features are recombined, which is the mechanism through which a colourisation prior "
         "is expressed. Convolutional feature extractors, which encode more generic low-level structure, "
         "are left untouched.")

    h2(doc, "5.5", "The Non-Standard Conditioning Adaptation")

    para(doc,
         "This section addresses the project's principal technical claim, and it is stated carefully "
         "because it is the point on which any assessment of originality properly turns.")

    para(doc,
         "Published ControlNet checkpoints are trained for structural conditioning signals: canny edge "
         "maps, depth maps, human pose skeletons, semantic segmentation masks and surface normals. Each "
         "of these shares a property — the conditioning image is already an explicit encoding of scene "
         "geometry. A canny map is literally a binary image of where the edges are. A depth map is "
         "literally a per-pixel distance. The network's task is to propagate an explicitly-supplied "
         "geometric constraint.")

    para(doc,
         "Raw grayscale or thermal intensity is a different kind of signal. Structure is present but "
         "implicit: it must be inferred from intensity gradients rather than read off directly. In the "
         "thermal case the relationship is weaker still, because intensity encodes temperature, and "
         "temperature boundaries do not reliably coincide with the visual object boundaries the model "
         "needs. A uniformly warm wall has a strong thermal gradient at its edge against cool sky and "
         "none at all where its paint colour changes.")

    para(doc,
         "The reasoned basis for expecting the transfer to work is that ControlNet's copied encoder is "
         "not an edge detector. It is a copy of the U-Net's own feature hierarchy, which was pretrained "
         "on natural images and therefore already contains general-purpose feature extractors capable of "
         "responding to intensity gradients. The zero convolutions then learn how much of each extracted "
         "feature to inject. Nothing in the architecture requires the conditioning input to be a "
         "pre-computed structural map; that is a property of how published checkpoints happen to have "
         "been trained, not of the mechanism.")

    para(doc,
         "That is an argument, not a proof, and it was treated as such. The adaptation was validated "
         "empirically. Chapter 11 reports a mean luminance correlation of 0.942 between generated output "
         "and conditioning input on held-out validation samples, which establishes that the network does "
         "in fact extract and enforce structure from raw intensity. Chapter 10 records the more "
         "difficult finding: in the thermal case the same adaptation is materially harder, because the "
         "warmest regions can be misinterpreted as foreground boundaries when they are merely warm "
         "surfaces.")

    h2(doc, "5.6", "The Freeze and Train Boundary")

    figure(doc, "fig_5_4_freeze_map", 5,
           "Parameter distribution across the five stacked models and the resulting freeze/train "
           "boundary.", width_cm=15.2)

    table(doc, 5, "Freeze and train decisions, with justification.",
          ["Component", "Status", "Justification"],
          [
              ["VAE", "Frozen", "Image compression is domain-agnostic; retraining would waste budget and risk latent drift"],
              ["CLIP text encoder", "Frozen", "Language understanding requires no adaptation for this task"],
              ["UNet backbone", "Frozen", "Preserves the pretrained visual prior, which is the entire reason for using SD"],
              ["LoRA adapters", "**Trainable**", "Small, targeted domain adaptation of attention behaviour"],
              ["ControlNet", "**Trainable**", "Must learn the conditioning mapping from scratch; no pretrained equivalent exists"],
          ],
          widths=[3.2, 2.4, 9.8], font_size=8.8)

    para(doc,
         "Approximately 363 million of roughly 1,380 million total parameters carry gradients, of which "
         "99.6 percent belong to ControlNet. The asymmetry is deliberate and reflects the difference in "
         "task difficulty: ControlNet must learn an entirely new capability, whereas the LoRA adapter "
         "need only nudge an already-competent generator.")

    h2(doc, "5.7", "Chapter Summary")

    para(doc,
         "The methodology composes a frozen Stable Diffusion v1.5 backbone with a fully trainable "
         "ControlNet and a small LoRA adapter on the attention projections. The distinctive element is "
         "conditioning ControlNet on raw intensity rather than a pre-computed structural map — an "
         "adaptation with no published recipe, justified by the structure of the injection mechanism and "
         "validated empirically rather than assumed.")
