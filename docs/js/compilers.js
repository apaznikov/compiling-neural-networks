/* Chapter 15: real compilers side by side. The pipeline map (hero): pick a compiler, its stages
   light up on one common pipeline with the names it uses, the libraries it hands work to, and the
   toy compiler's chapter for each stage. Then: the toy compiler through the same eight stages, one
   graph spelled in five IRs, partitioning a graph between an accelerator and a fallback, a
   comparison table with filters, a "which would you choose" widget, and the recorded torch.compile
   modes.

   Built in this script on top of window.TC: the partitioner (BYOC / execution-provider style) and
   the printers that spell a toy graph in the syntax of FX, jaxprs, StableHLO, Relax and ONNX.
   Those printers follow each IR's documented syntax; they are illustrations, not the tools' output.
   Facts about the compilers are stated with the document they come from, in the page text. */
{
const {$, esc, nf, seg, safe, lang, pl, answered, t: tr} = window.G, TC = window.TC;
const ru = lang === 'ru';

const STAGES = ru
  ? ['Захват', 'Графовый IR', 'Проходы по графу', 'Слияние и разбиение', 'IR циклов и ядер', 'Расписание и настройка', 'Код и библиотеки', 'Среда выполнения']
  : ['Capture', 'Graph IR', 'Graph passes', 'Fusion and partitioning', 'Loop and kernel IR', 'Scheduling and tuning', 'Code and libraries', 'Runtime'];
const TOYCH = [[['capture', 2]], [['toyc', 3], ['mlir', 9]], [['passes', 4]], [['fusion', 5]], [['schedules', 6], ['polyhedral', 7]], [['autotune', 12], ['matmul', 8]], [['codegen', 10], ['gpu', 11]], [['shapes', 13], ['workshop', 16]]];

/* own: the compiler does it; part: partly, or only when asked; ext: another tool does it; none: not part of it */
const D = (en, r) => ru ? r : en;
const CC = [
 {k: 'xla', name: 'XLA', sub: D('JAX, TensorFlow, PyTorch/XLA', 'JAX, TensorFlow, PyTorch/XLA'), st: [
  ['ext', 'jaxpr → StableHLO', D('XLA does not read Python. JAX traces a function into a jaxpr and lowers it to StableHLO; TensorFlow and PyTorch/XLA build HLO from their own graphs.', 'XLA не читает Python. JAX трассирует функцию в jaxpr и понижает её до StableHLO; TensorFlow и PyTorch/XLA строят HLO из своих графов.')],
  ['own', 'HLO', D('HLO: computations made of operations on arrays whose shapes are static at compile time. StableHLO, the versioned and portable form, is the usual input (OpenXLA: "Operation semantics", "StableHLO Specification").', 'HLO: вычисления из операций над массивами, формы которых статичны при компиляции. Обычный вход — StableHLO, версионированная переносимая форма (OpenXLA: «Operation semantics», «StableHLO Specification»).')],
  ['own', D('HLO pass pipelines', 'конвейеры HLO-проходов'), D('Pipelines of HLO-to-HLO passes, many run to a fixed point: algebraic simplification, constant folding, CSE, DCE; layout assignment, which picks a physical layout for every array; sharding propagation and SPMD partitioning for programs spread over many devices.', 'Конвейеры проходов HLO → HLO: алгебраическое упрощение, свёртка констант, CSE, DCE; назначение раскладок, выбирающее физическую раскладку каждого массива; распространение шардирования и SPMD-разбиение для программ на многих устройствах. Многие из этих проходов повторяются, пока граф не перестанет меняться.')],
  ['own', D('fusion instructions', 'инструкции fusion'), D('Fusion passes merge producer–consumer chains into fusion instructions (loop fusions, input fusions for reductions, output fusions). Multi-output fusion lets siblings share a kernel. On GPU, a priority-based pass orders the merges by estimated benefit.', 'Проходы слияния объединяют цепочки производитель–потребитель в инструкции fusion (циклические, входные для редукций, выходные). Слияние с несколькими выходами позволяет соседям делить ядро. На GPU проход с приоритетами упорядочивает слияния по оценке выгоды.')],
  ['own', D('emitters → LLVM IR, Triton', 'эмиттеры → LLVM IR, Triton'), D('Each fusion is turned into code by an emitter for its kind (loops over the output, reductions, transposes), producing LLVM IR; on NVIDIA GPUs, XLA can emit matmul fusions through Triton.', 'Каждое слияние превращает в код эмиттер своего вида (циклы по выходу, редукции, транспонирования) — получается LLVM IR; на GPU NVIDIA XLA может порождать слияния с матричным умножением через Triton.')],
  ['part', D('GEMM and convolution autotuning', 'автотюнинг GEMM и свёрток'), D('On GPU, XLA times candidate implementations of matmuls and convolutions (library algorithms, Triton tilings) and keeps the fastest. Code for the other fusions follows fixed heuristics, with no general schedule search.', 'На GPU XLA замеряет варианты матричных умножений и свёрток (алгоритмы библиотек, тайлинги Triton) и оставляет быстрейший. Код остальных слияний следует фиксированным эвристикам, общего поиска расписаний для них нет.')],
  ['own', 'LLVM → PTX, x86, …', D('LLVM generates machine code for the emitted fusions. Matmuls and convolutions are often library calls: cuBLAS or cuBLASLt and cuDNN on NVIDIA GPUs, Eigen-based kernels on CPU.', 'LLVM порождает машинный код для слияний. Матричные умножения и свёртки часто — вызовы библиотек: cuBLAS или cuBLASLt и cuDNN на GPU NVIDIA, ядра на основе Eigen на процессоре.'), ['cuBLAS', 'cuDNN', 'Eigen']],
  ['own', D('buffer assignment, PJRT', 'назначение буферов, PJRT'), D('Buffer assignment places every array in a few buffers allocated once, sharing memory between arrays whose lifetimes do not overlap, all at compile time. Frameworks run executables through PJRT, the plugin interface between frameworks and devices.', 'Назначение буферов размещает все массивы в нескольких заранее выделенных буферах, деля память между массивами с непересекающимися временами жизни, — и всё при компиляции. Фреймворки запускают исполняемые модули через PJRT, интерфейс подключения устройств к фреймворкам.')]]},
 {k: 'tvm', name: 'TVM', sub: D('Apache TVM, Relax', 'Apache TVM, Relax'), st: [
  ['ext', D('frontends', 'импорт'), D('TVM imports models: from PyTorch (an ExportedProgram from torch.export, or an FX graph), from ONNX and other formats.', 'TVM импортирует модели: из PyTorch (ExportedProgram из torch.export или FX-граф), из ONNX и других форматов.')],
  ['own', 'Relax (IRModule)', D('An IRModule holds Relax functions, the graph level, with symbolic shapes as first-class annotations, next to TensorIR functions. Relax replaced Relay ("Relax: Composable Abstractions for End-to-End Dynamic Machine Learning").', 'IRModule содержит функции Relax — графовый уровень, где символьные формы — полноправные аннотации, — рядом с функциями TensorIR. Relax сменил Relay («Relax: Composable Abstractions for End-to-End Dynamic Machine Learning»).')],
  ['own', D('Relax passes', 'проходы Relax'), D('Passes such as constant folding, canonicalisation of bindings and dead-code elimination; LegalizeOps lowers each high-level operator to a TensorIR function.', 'Проходы вроде свёртки констант, канонизации связываний и удаления мёртвого кода; LegalizeOps понижает каждый высокоуровневый оператор до функции TensorIR.')],
  ['own', 'FuseOps, FuseTIR', D('Operators are classed by pattern (elementwise, broadcast, injective, reduction, out-elementwise-fusable); FuseOps groups them, FuseTIR merges the TensorIR functions of a group into one.', 'Операторы делятся по шаблону (поэлементный, broadcast, инъективный, редукция, «можно слить поэлементный выход»); FuseOps группирует их, FuseTIR сливает функции TensorIR группы в одну.')],
  ['own', 'TensorIR', D('TensorIR: loop nests made of blocks that declare their iteration domains, changed by schedule primitives (split, reorder, tile, bind to GPU threads, tensorize). Tensor Expression (TE) is an older way to write them ("TensorIR: An Abstraction for Automatic Tensorized Program Optimization").', 'TensorIR: гнёзда циклов из блоков, объявляющих свои области итераций, которые меняются примитивами расписания (split, reorder, tile, привязка к потокам GPU, tensorize). Tensor Expression (TE) — более старый способ их записи («TensorIR: An Abstraction for Automatic Tensorized Program Optimization»).')],
  ['own', 'MetaSchedule', D('MetaSchedule searches each TensorIR function\'s schedule space, measuring candidates on the device and training a cost model; it succeeds AutoTVM and Ansor. DLight gives rule-based GPU schedules with no search.', 'MetaSchedule ищет в пространстве расписаний каждой функции TensorIR, замеряя кандидатов на устройстве и обучая модель стоимости; это преемник AutoTVM и Ansor. DLight даёт расписания для GPU по правилам, без поиска.')],
  ['own', D('LLVM, CUDA, Metal, Vulkan, WebGPU', 'LLVM, CUDA, Metal, Vulkan, WebGPU'), D('Code generators for many targets through LLVM and source backends. BYOC ("Bring Your Own Codegen") partitions a model so that some subgraphs go to libraries or other compilers: cuBLAS, cuDNN, CUTLASS, DNNL (oneDNN), TensorRT.', 'Генераторы кода для многих целей через LLVM и текстовые бэкенды. BYOC («Bring Your Own Codegen») разбивает модель так, что часть подграфов уходит библиотекам или другим компиляторам: cuBLAS, cuDNN, CUTLASS, DNNL (oneDNN), TensorRT.'), ['cuBLAS', 'cuDNN', 'CUTLASS', 'oneDNN']],
  ['own', D('Relax VM', 'Relax VM'), D('Compiled modules run on the Relax virtual machine, with tensor allocations planned statically where shapes allow; a module can be exported as a shared library.', 'Скомпилированный модуль выполняется виртуальной машиной Relax, выделения памяти под тензоры планируются статически, где позволяют формы; модуль можно экспортировать как разделяемую библиотеку.')]]},
 {k: 'inductor', name: 'torch.compile', sub: D('Dynamo, AOTAutograd, Inductor', 'Dynamo, AOTAutograd, Inductor'), st: [
  ['own', D('TorchDynamo → FX', 'TorchDynamo → FX'), D('TorchDynamo captures FX graphs from Python bytecode, with guards and graph breaks (chapter 2).', 'TorchDynamo захватывает FX-графы из байткода Python, с охранными условиями (guards) и разрывами графа (глава 2).')],
  ['own', D('FX graphs of ATen ops', 'FX-графы операций ATen'), D('AOTAutograd traces the forward and the backward into FX graphs of ATen operations, functionalised (no in-place mutation), and splits them into a forward and a backward graph.', 'AOTAutograd трассирует прямой и обратный проходы в FX-графы операций ATen, функционализированные (без изменений на месте), и делит их на граф прямого и граф обратного прохода.')],
  ['own', D('decompositions, pattern passes', 'разложения, проходы по шаблонам'), D('Most ATen operations are decomposed into a smaller core set. Pattern-matcher passes rewrite known subgraphs. The min-cut partitioner decides which activations to save for the backward and which to recompute.', 'Большинство операций ATen раскладывается в меньший базовый набор. Проходы сопоставления шаблонов переписывают известные подграфы. Разбиение по минимальному разрезу решает, какие активации сохранить для обратного прохода, а какие пересчитать.')],
  ['own', D('Inductor scheduler', 'планировщик Inductor'), D('Inductor lowers each operation into its loop-level IR; its scheduler fuses nodes over the same iteration space into kernels: pointwise chains, pointwise work into reductions, and epilogues into a matmul when a Triton template, not a library call, computes it.', 'Inductor понижает каждую операцию до своего IR уровня циклов; его планировщик сливает узлы с общим пространством итераций в ядра: цепочки поэлементных операций, поэлементную работу в редукции, эпилоги — в умножение, если его считает шаблон Triton, а не вызов библиотеки.')],
  ['own', D('Inductor IR → Triton, C++', 'IR Inductor → Triton, C++'), D('Inductor\'s IR describes each buffer by a function from index to value (Pointwise, Reduction). Code generation turns fused groups into Triton kernels for GPUs, or C++ with OpenMP and vector instructions for CPUs ("TorchInductor: a PyTorch-native Compiler with Define-by-Run IR and Symbolic Shapes").', 'IR Inductor описывает каждый буфер функцией от индекса к значению (Pointwise, Reduction). Генерация кода превращает слитые группы в ядра Triton для GPU или в C++ с OpenMP и векторными инструкциями для процессоров («TorchInductor: a PyTorch-native Compiler with Define-by-Run IR and Symbolic Shapes»).')],
  ['part', 'max-autotune', D('By default, heuristics choose the Triton configurations. mode="max-autotune" benchmarks matmul templates (Triton, and CUTLASS where enabled) against the library call and keeps the fastest; the recorded run below times all modes.', 'По умолчанию конфигурации Triton выбирают эвристики. mode="max-autotune" сравнивает по времени шаблоны умножения (Triton и, если включён, CUTLASS) с вызовом библиотеки и оставляет быстрейший; записанный ниже прогон измеряет все режимы.')],
  ['own', D('Triton → PTX; C++ compiler', 'Triton → PTX; компилятор C++'), D('Matmuls and convolutions default to "extern kernels", calls into ATen, which uses cuBLAS and cuDNN on NVIDIA GPUs and oneDNN or MKL on CPUs.', 'Умножения матриц и свёртки по умолчанию — «внешние ядра», вызовы ATen, которые на GPU NVIDIA идут в cuBLAS и cuDNN, на процессоре — в oneDNN или MKL.'), ['cuBLAS', 'cuDNN', 'oneDNN']],
  ['own', D('Python wrapper, CUDA graphs, AOTInductor', 'обёртка на Python, CUDA graphs, AOTInductor'), D('The output is a Python module that allocates buffers and launches kernels. mode="reduce-overhead" replays it as CUDA graphs; AOTInductor emits a C++ wrapper in a shared library, for deployment without Python.', 'На выходе — модуль Python, который выделяет буферы и запускает ядра. mode="reduce-overhead" воспроизводит его через CUDA graphs; AOTInductor выдаёт обёртку на C++ в разделяемой библиотеке, для развёртывания без Python.')]]},
 {k: 'iree', name: 'IREE', sub: D('MLIR end to end', 'MLIR от начала до конца'), st: [
  ['ext', D('importers', 'импорт'), D('IREE starts from MLIR produced by importers: StableHLO from JAX and TensorFlow, the torch dialect from PyTorch (iree-turbine), ONNX through torch-mlir, TOSA from TFLite.', 'IREE начинает с MLIR от импортёров: StableHLO из JAX и TensorFlow, диалект torch из PyTorch (iree-turbine), ONNX через torch-mlir, TOSA из TFLite.')],
  ['own', D('linalg on tensors', 'linalg на тензорах'), D('Input dialects are converted to linalg and other upstream MLIR dialects on tensors; the whole compiler is a sequence of MLIR passes (chapter 9).', 'Входные диалекты переводятся в linalg и другие общие диалекты MLIR на тензорах; весь компилятор — последовательность проходов MLIR (глава 9).')],
  ['own', D('global optimisation', 'глобальная оптимизация'), D('Graph-level passes: evaluating constant expressions at compile time, moving and folding transposes and reshapes, choosing data layouts.', 'Проходы уровня графа: вычисление константных выражений при компиляции, перенос и свёртка транспонирований и reshape, выбор раскладок данных.')],
  ['own', D('flow: dispatch regions', 'flow: области dispatch'), D('Dispatch region formation groups operations into regions, each of which becomes one device kernel, a "dispatch"; the flow dialect represents dispatches and the tensors between them.', 'Формирование областей dispatch группирует операции в области, каждая из которых станет одним ядром устройства — «dispatch»; диалект flow описывает их и тензоры между ними.')],
  ['own', D('hal.executable: linalg → vector', 'hal.executable: linalg → vector'), D('Each dispatch is compiled on its own by a codegen pipeline for the target: tiling and distribution to workgroups, vectorisation, lowering to the target\'s dialect (LLVM, SPIR-V, NVVM, ROCDL).', 'Каждый dispatch компилируется отдельно конвейером генерации кода под цель: тайлинг и распределение по рабочим группам, векторизация, понижение до диалекта цели (LLVM, SPIR-V, NVVM, ROCDL).')],
  ['part', D('lowering configurations', 'конфигурации понижения'), D('Tile sizes and the pipeline for each dispatch come from per-target heuristics, recorded as attributes on the operations; tuning can replace them.', 'Размеры тайлов и конвейер для каждого dispatch задают эвристики цели, записанные атрибутами на операциях; настройка может их заменить.')],
  ['own', D('LLVM, SPIR-V, Metal', 'LLVM, SPIR-V, Metal'), D('Code is generated for each target: CPUs, Vulkan, CUDA, ROCm, Metal. On some CPUs matmul inner loops can call IREE\'s own microkernels ("ukernels"); vendor libraries are not the default path.', 'Код порождается для каждой цели: процессоры, Vulkan, CUDA, ROCm, Metal. На некоторых процессорах внутренние циклы умножения могут вызывать собственные микроядра IREE («ukernels»); библиотеки производителей — не путь по умолчанию.'), ['ukernels']],
  ['own', 'stream, HAL, VM', D('The stream dialect schedules dispatches and copies asynchronously. The HAL (hardware abstraction layer) is a small runtime API of devices, buffers, command buffers and executables; host code becomes a bytecode module for IREE\'s VM, or C.', 'Диалект stream асинхронно планирует dispatch и копирования. HAL (слой абстракции оборудования) — маленький API среды выполнения: устройства, буферы, командные буферы, исполняемые модули; код хоста становится байткодом для VM IREE или кодом на C.')]]},
 {k: 'triton', name: 'Triton', sub: D('block-level kernels', 'ядра на уровне блоков'), st: [
  ['none', '—', D('There is nothing to capture, because you write the kernel. @triton.jit reads the Python function\'s source (its syntax tree) instead of tracing a run.', 'Захватывать нечего, потому что ядро пишете вы. @triton.jit читает исходный текст функции Python (её синтаксическое дерево) вместо трассировки её выполнения.')],
  ['none', '—', D('There is no graph, because a Triton program is one kernel.', 'Графа нет, потому что программа на Triton — одно ядро.')],
  ['none', '—', D('No graph passes.', 'Проходов по графу нет.')],
  ['ext', D('the kernel\'s author', 'автор ядра'), D('Fusion is whatever the author writes into one kernel. Inductor generates Triton kernels with fusion already decided.', 'Слияние — то, что автор написал в одно ядро. Inductor порождает ядра Triton, где слияние уже решено.')],
  ['own', D('Triton IR → TritonGPU IR', 'Triton IR → TritonGPU IR'), D('Programs work on blocks of tensors. Triton IR, an MLIR dialect, is lowered to TritonGPU IR, which gives every tensor a layout: how its elements map to threads, warps and registers, or to shared memory ("Triton: An Intermediate Language and Compiler for Tiled Neural Network Computations").', 'Программы работают с блоками тензоров. Triton IR, диалект MLIR, понижается до TritonGPU IR, где у каждого тензора есть раскладка: как его элементы распределены по потокам, варпам и регистрам или по разделяемой памяти («Triton: An Intermediate Language and Compiler for Tiled Neural Network Computations»).')],
  ['part', '@triton.autotune', D('triton.autotune times a list of configurations (block sizes, num_warps, num_stages) the first time a key is seen and caches the fastest.', 'triton.autotune замеряет список конфигураций (размеры блоков, num_warps, num_stages) при первом появлении ключа и запоминает быстрейшую.')],
  ['own', D('LLVM IR → PTX → cubin', 'LLVM IR → PTX → cubin'), D('Passes on TritonGPU IR coalesce memory accesses, pipeline loads in software and use tensor-core instructions; LLVM then emits PTX, assembled by ptxas for NVIDIA, or AMDGCN for AMD. Chapter 11 follows one kernel through every stage, recorded.', 'Проходы по TritonGPU IR объединяют обращения к памяти, конвейеризуют загрузки и используют инструкции тензорных ядер; затем LLVM порождает PTX, который собирает ptxas для NVIDIA, или AMDGCN для AMD. Глава 11 проводит одно ядро через все стадии по записи.')],
  ['part', D('launcher, JIT cache', 'запуск, кэш JIT'), D('A small launcher runs the kernel over a grid; compiled kernels are cached by argument types and specialisations, such as integer arguments divisible by 16.', 'Маленький запускатель выполняет ядро на сетке; скомпилированные ядра кэшируются по типам аргументов и специализациям, например делимости целых аргументов на 16.')]]},
 {k: 'ort', name: 'ONNX Runtime', sub: D('graph optimiser and kernel libraries', 'оптимизатор графа и библиотеки ядер'), st: [
  ['ext', D('an ONNX file', 'файл ONNX'), D('Models arrive as ONNX files, exported by torch.onnx.export, tf2onnx and others.', 'Модели приходят файлами ONNX, экспортированными torch.onnx.export, tf2onnx и другими.')],
  ['own', D('ONNX graph', 'граф ONNX'), D('The ONNX graph, loaded into an in-memory graph that optimisers and execution providers work on.', 'Граф ONNX, загруженный в граф в памяти, с которым работают оптимизаторы и провайдеры исполнения.')],
  ['own', D('optimisation levels', 'уровни оптимизации'), D('Basic optimisations (constant folding, removing redundant nodes), extended ones (fusions such as GELU, layer normalisation and attention for transformer models) and layout optimisations ("Graph Optimizations in ONNX Runtime").', 'Базовые оптимизации (свёртка констант, удаление лишних узлов), расширенные (слияния вроде GELU, нормализации слоя и внимания для трансформеров) и оптимизации раскладки («Graph Optimizations in ONNX Runtime»).')],
  ['own', D('execution providers', 'провайдеры исполнения'), D('Partitioning: each execution provider (CUDA, TensorRT, OpenVINO, DirectML, CoreML and others) claims the subgraphs it can run; what is left runs on the CPU provider.', 'Разбиение: каждый провайдер исполнения (CUDA, TensorRT, OpenVINO, DirectML, CoreML и другие) забирает подграфы, которые умеет выполнять; остальное выполняет провайдер для процессора.')],
  ['none', D('hand-written kernels', 'ядра, написанные вручную'), D('There is no loop-level IR. Every operator has hand-written kernels in each provider.', 'IR уровня циклов нет. У каждого оператора есть написанные вручную ядра в каждом провайдере.')],
  ['none', '—', D('There is no schedule search. Providers choose among their own kernels.', 'Поиска расписаний нет. Провайдеры выбирают среди своих ядер.')],
  ['lib', D('kernel libraries', 'библиотеки ядер'), D('The CPU provider uses MLAS, ONNX Runtime\'s own math library. The CUDA provider calls cuBLAS and cuDNN. Other providers bring their vendor\'s library or compiler.', 'Провайдер для процессора использует MLAS, собственную математическую библиотеку ONNX Runtime. Провайдер CUDA вызывает cuBLAS и cuDNN. Другие провайдеры приносят библиотеку или компилятор своего производителя.'), ['MLAS', 'cuBLAS', 'cuDNN']],
  ['own', 'InferenceSession', D('An InferenceSession plans execution and memory (an arena allocator) and runs the graph; the optimised graph can be saved once and loaded later.', 'InferenceSession планирует выполнение и память (выделение из арены) и выполняет граф; оптимизированный граф можно сохранить один раз и загружать потом.')]]},
 {k: 'trt', name: 'TensorRT', sub: D('NVIDIA inference builder', 'сборщик движков инференса NVIDIA'), st: [
  ['ext', D('ONNX parser, Torch-TensorRT', 'парсер ONNX, Torch-TensorRT'), D('Networks come from the ONNX parser, from Torch-TensorRT (which starts from torch.export or Dynamo), or from the network definition API.', 'Сети приходят из парсера ONNX, из Torch-TensorRT (он начинает с torch.export или Dynamo) или из API определения сети.')],
  ['own', 'INetworkDefinition', D('A network of layers and tensors.', 'Сеть из слоёв и тензоров.')],
  ['own', D('builder optimisations', 'оптимизации сборщика'), D('The builder folds constants, removes layers whose results are unused, and picks a precision per layer (FP32, FP16, INT8, FP8) within what the network allows.', 'Сборщик сворачивает константы, удаляет слои с неиспользуемыми результатами и выбирает точность для каждого слоя (FP32, FP16, INT8, FP8) в пределах, разрешённых сетью.')],
  ['own', D('layer and tensor fusion', 'слияние слоёв и тензоров'), D('Layers are fused, for example a convolution with its bias and activation, and copies between layers are removed.', 'Слои сливаются, например свёртка со смещением и активацией, а копирования между слоями убираются.')],
  ['none', D('not exposed', 'не открыт'), D('TensorRT has no public loop-level IR. Its kernels come from its own library and kernel generators.', 'Открытого IR уровня циклов у TensorRT нет. Ядра берутся из его собственной библиотеки и генераторов.')],
  ['own', D('tactic timing', 'замер тактик'), D('For each layer the builder times candidate kernels ("tactics") on the GPU it runs on and keeps the fastest; a timing cache keeps the results between builds.', 'Для каждого слоя сборщик замеряет ядра-кандидаты («тактики») на той GPU, где работает, и оставляет быстрейшее; кэш замеров хранит результаты между сборками.')],
  ['lib', D('kernel library', 'библиотека ядер'), D('Kernels from TensorRT\'s own library; cuBLAS and cuDNN can be enabled as additional tactic sources.', 'Ядра из собственной библиотеки TensorRT; cuBLAS и cuDNN можно включить как дополнительные источники тактик.'), ['TensorRT', 'cuBLAS', 'cuDNN']],
  ['own', D('serialised engine', 'сериализованный движок'), D('The result is an engine built, by default, for one GPU model and one TensorRT version, saved to a file and run by an execution context; dynamic shapes need optimisation profiles (min, opt, max).', 'Результат — движок, собранный по умолчанию для одной модели GPU и одной версии TensorRT, сохранённый в файл и выполняемый контекстом исполнения; динамическим формам нужны профили оптимизации (min, opt, max).')]]},
 {k: 'halide', name: 'Halide', sub: D('algorithm and schedule', 'алгоритм и расписание'), st: [
  ['none', D('a language of its own', 'свой язык'), D('Programs are written in Halide, embedded in C++ or Python, as Funcs defined over integer variables. There is nothing to capture.', 'Программы пишутся на Halide, встроенном в C++ или Python, в виде функций Func над целыми переменными. Захватывать нечего.')],
  ['own', D('pipeline of Funcs', 'конвейер Func'), D('A pipeline is a graph of Funcs, each a pure function over an unbounded integer domain, plus reductions over explicit domains (RDom).', 'Конвейер — граф функций Func, каждая — чистая функция над неограниченной целочисленной областью, плюс редукции по явным областям (RDom).')],
  ['own', D('bounds inference', 'вывод границ'), D('Lowering infers which region of every Func each consumer needs, and simplifies the result.', 'Понижение выводит, какая область каждой Func нужна каждому потребителю, и упрощает результат.')],
  ['own', 'compute_at, compute_inline', D('Fusion is a scheduling decision. The directives compute_inline, compute_at and store_at place a producer inside its consumer\'s loops (chapter 6).', 'Слияние — решение расписания. Директивы compute_inline, compute_at и store_at помещают производителя в циклы потребителя (глава 6).')],
  ['own', D('Halide IR (Stmt)', 'Halide IR (Stmt)'), D('Lowering produces loop nests in Halide\'s imperative IR, following the schedule: split, reorder, tile, vectorize, parallel, gpu_blocks ("Halide: A Language and Compiler for Optimizing Parallelism, Locality, and Recomputation in Image Processing Pipelines").', 'Понижение строит гнёзда циклов в императивном IR Halide по расписанию: split, reorder, tile, vectorize, parallel, gpu_blocks («Halide: A Language and Compiler for Optimizing Parallelism, Locality, and Recomputation in Image Processing Pipelines»).')],
  ['part', D('schedules, autoschedulers', 'расписания, автопланировщики'), D('Schedules are written by hand, or produced by one of the autoschedulers that ship with Halide, one of which learns a cost model ("Learning to Optimize Halide with Tree Search and Random Programs").', 'Расписания пишутся вручную или строятся одним из автопланировщиков, поставляемых с Halide; один из них обучает модель стоимости («Learning to Optimize Halide with Tree Search and Random Programs»).')],
  ['own', D('LLVM; C, Metal, Vulkan', 'LLVM; C, Metal, Vulkan'), D('Code generation through LLVM for CPUs and GPUs, source backends (C, OpenCL, Metal, Vulkan), and DSPs such as Hexagon.', 'Генерация кода через LLVM для процессоров и GPU, текстовые бэкенды (C, OpenCL, Metal, Vulkan) и сигнальные процессоры вроде Hexagon.')],
  ['part', D('AOT generators, small runtime', 'генераторы AOT, малая среда'), D('Generators compile a pipeline ahead of time into a static library and a header with a small runtime; JIT compilation is also available.', 'Генераторы заранее компилируют конвейер в статическую библиотеку и заголовок с маленькой средой выполнения; есть и JIT.')]]},
 {k: 'mlir', name: 'MLIR', sub: D('infrastructure, not a compiler', 'инфраструктура, а не компилятор'), st: [
  ['ext', D('importers', 'импортёры'), D('MLIR is not a compiler on its own. Importers such as torch-mlir and StableHLO\'s produce its dialects.', 'MLIR сам по себе не компилятор. Его диалекты порождают импортёры вроде torch-mlir и StableHLO.')],
  ['own', 'stablehlo, tosa, linalg', D('Graph-level dialects; linalg on tensors is the common meeting point (chapter 9).', 'Диалекты уровня графа; общая точка встречи — linalg на тензорах (глава 9).')],
  ['own', 'canonicalize, cse', D('Shared infrastructure: folding hooks, canonicalisation patterns, the greedy rewrite driver, CSE (chapter 4).', 'Общая инфраструктура: хуки свёртки, шаблоны канонизации, жадный движок переписываний, CSE (глава 4).')],
  ['own', D('linalg fusion, tile and fuse', 'слияние linalg, tile-and-fuse'), D('Elementwise fusion of linalg operations, and fusion through tiling: tile the consumer and compute the producer\'s tile inside it.', 'Поэлементное слияние операций linalg и слияние через тайлинг: разбить потребителя на тайлы и вычислять тайл производителя внутри.')],
  ['own', 'scf, affine, vector, memref', D('Loops (scf, affine), vectors, buffers (memref), and bufferisation from tensors to buffers.', 'Циклы (scf, affine), векторы, буферы (memref) и буферизация от тензоров к буферам.')],
  ['part', D('transform dialect', 'диалект transform'), D('Schedules can be written as transform-dialect scripts; search is left to the compilers built on MLIR.', 'Расписания можно писать скриптами диалекта transform; поиск оставлен компиляторам, построенным на MLIR.')],
  ['own', 'llvm, nvvm, rocdl, spirv', D('Lowering to the LLVM dialect and to GPU dialects, then translation to LLVM IR or SPIR-V.', 'Понижение до диалекта llvm и диалектов GPU, затем перевод в LLVM IR или SPIR-V.')],
  ['none', '—', D('Runtimes belong to the projects built on MLIR (IREE\'s HAL, for example); MLIR\'s JIT execution engine serves mostly tests.', 'Среды выполнения — дело проектов на MLIR (например, HAL в IREE); JIT-движок самого MLIR служит в основном для тестов.')]]},
 {k: 'max', name: 'Mojo / MAX', sub: D('Modular', 'Modular'), st: [
  ['part', D('MAX Graph API', 'MAX Graph API'), D('Graphs are built with the MAX Graph Python API, or loaded from supported model formats (Modular documentation).', 'Графы строятся через Python API MAX Graph или загружаются из поддерживаемых форматов моделей (документация Modular).')],
  ['own', D('MAX graph', 'граф MAX'), D('Modular describes MAX\'s graph compiler as built on MLIR; its internal IRs are not documented in detail.', 'Modular описывает графовый компилятор MAX как построенный на MLIR; его внутренние IR подробно не документированы.')],
  ['own', D('graph compiler', 'графовый компилятор'), D('Graph optimisation inside the graph compiler; not documented in detail.', 'Оптимизация графа внутри графового компилятора; подробно не документирована.')],
  ['own', D('graph compiler', 'графовый компилятор'), D('Fusion inside the graph compiler; not documented in detail.', 'Слияние внутри графового компилятора; подробно не документировано.')],
  ['own', D('Mojo kernels', 'ядра на Mojo'), D('Kernels are written in Mojo, a Python-like systems language built on MLIR, with explicit control of SIMD width, tiling and parallelism.', 'Ядра пишутся на Mojo, похожем на Python системном языке на основе MLIR, с явным управлением шириной SIMD, тайлингом и параллелизмом.')],
  ['none', '—', D('Not covered here.', 'Здесь не рассматривается.')],
  ['own', 'MLIR → LLVM', D('Mojo compiles through MLIR and LLVM to CPU and GPU code.', 'Mojo компилируется через MLIR и LLVM в код для процессоров и GPU.')],
  ['own', D('MAX engine, serving', 'движок MAX, сервинг'), D('A runtime for inference and a serving layer.', 'Среда выполнения для инференса и слой сервинга.')]]},
 {k: 'toyc', name: D('toyc (this course)', 'toyc (этот курс)'), sub: D('the toy compiler', 'игрушечный компилятор'), st: [
  ['own', D('tracer (ch. 2), toy language', 'трассировщик (гл. 2), игрушечный язык'), D('Programs are written in the toy language; chapter 2\'s tracer turns a Python subset into the same graphs.', 'Программы пишутся на игрушечном языке; трассировщик главы 2 превращает подмножество Python в такие же графы.')],
  ['own', D('TC graph (SSA)', 'граф TC (SSA)'), D('Nodes with an operation, arguments and a shape, in SSA form (chapter 3).', 'Узлы с операцией, аргументами и формой, в форме SSA (глава 3).')],
  ['own', 'fold, simplify, cse, dce, decompose', D('Passes that each return a new graph and a log (chapter 4).', 'Проходы, каждый возвращает новый граф и журнал (глава 4).')],
  ['own', 'TC.fuse', D('Epilogue, prologue and elementwise fusion, with a legality check (chapter 5).', 'Слияние эпилогов, прологов и поэлементных цепочек, с проверкой допустимости (глава 5).')],
  ['own', D('loops per kernel', 'циклы на ядро'), D('Each kernel is emitted as a loop nest; chapters 6 and 7 transform such nests.', 'Каждое ядро выдаётся гнездом циклов; главы 6 и 7 преобразуют такие гнёзда.')],
  ['part', D('chapter 12', 'глава 12'), D('The toy\'s code generator uses fixed loop orders; chapter 12 searches tile sizes on top of it.', 'Генератор кода игрушечного компилятора использует фиксированный порядок циклов; глава 12 ищет размеры тайлов поверх него.')],
  ['own', 'JS, C, WGSL', D('TC.compileJS, TC.codegenC, TC.codegenWGSL (chapters 10 and 11).', 'TC.compileJS, TC.codegenC, TC.codegenWGSL (главы 10 и 11).')],
  ['own', D('TC.plan, WebGPU host', 'TC.plan, хост WebGPU'), D('A buffer plan with reuse (chapter 13) and the host code that runs WGSL kernels (chapter 16).', 'План буферов с повторным использованием (глава 13) и код хоста, запускающий ядра WGSL (глава 16).')]]},
];

/* ---------------- hero: the pipeline map ---------------- */
// the map opens on XLA's fusion stage: torch.compile's code stage holds the answer to the Predict below
let cur = 0, stage = 3, mmShown = false;
const OWN = ru ? {own: 'делает сам', part: 'частично или по запросу', ext: 'делает другой инструмент', none: 'нет', lib: 'вызывает библиотеки'} : {own: 'does it itself', part: 'partly, or on request', ext: 'another tool does it', none: 'not part of it', lib: 'calls libraries'};
const chName = (s, n) => `${ru ? 'гл.' : 'ch.'} ${n}`;
// the status in words on every card and cell, so that it does not rest on colour and border style alone
const STW = ru ? {own: 'сам', part: 'частично', ext: 'другой инструмент', none: 'нет', lib: 'библиотеки'} : {own: 'itself', part: 'partly', ext: 'another tool', none: 'not part', lib: 'libraries'};
const GATE = ru ? 'То, что torch.compile делает на этой стадии, отвечает на <a href="#p-mm">вопрос «Предскажите» ниже</a>.' : 'What torch.compile does at this stage answers <a href="#p-mm">the Predict below</a>.';
const hid = (k, i) => k === 'inductor' && i === 6 && !mmShown && !answered('p-mm');
// a gated stage keeps a '?' where its library tags go: an empty place would read as 'no libraries', a wrong answer
const QT = ru ? 'библиотеки: после ответа на вопрос ниже' : 'libraries: after you answer the Predict below';
const QTAG = `<span class="lb"><i title="${QT}" aria-hidden="true">?</i><span class="vh">${QT}</span></span>`;
function hero() {
  const c = CC[cur];
  $('pl').innerHTML = STAGES.map((s, i) => {
    const [o, ir, , libs0] = c.st[i], q = hid(c.k, i) && libs0, libs = hid(c.k, i) ? null : libs0;
    return `<button class="st ${o}${i === stage ? ' on' : ''}" type="button" data-i="${i}" aria-pressed="${i === stage}"><span class="sn">${i + 1}. ${esc(s)}</span><b>${esc(ir)}</b>${libs ? `<span class="lb">${libs.map(l => `<i>${esc(l)}</i>`).join('')}</span>` : q ? QTAG : ''}<span class="tc">${STW[o]} · ${TOYCH[i].map(([sl, n]) => chName(sl, n)).join(', ')}</span></button>`;
  }).join('');
  const [o, ir, t, libs] = c.st[stage];
  if (hid(c.k, stage)) {
    $('plD').innerHTML = `<div class="dh"><p class="h3">${esc(c.name)} · ${esc(STAGES[stage])}</p></div><p class="gated"><span>${GATE}</span> <button class="btn sm" type="button" id="plShow">${esc(tr('showAnyway'))}</button></p>`;
    $('plShow').onclick = () => { mmShown = true; safe(hero); $('pl').querySelector(`[data-i="${stage}"]`)?.focus(); };
  } else
  $('plD').innerHTML = `<div class="dh"><span class="badge ${o}">${OWN[o]}</span><p class="h3">${esc(c.name)} · ${esc(STAGES[stage])}: <code>${esc(ir)}</code></p></div><p>${esc(t)}</p>${libs ? `<p class="m">${ru ? 'Передаёт работу' : 'Hands work to'}: ${libs.map(l => `<b class="lbx">${esc(l)}</b>`).join(' ')}</p>` : ''}<p class="m">${ru ? 'Эта стадия в курсе' : 'This stage in the course'}: ${TOYCH[stage].map(([sl, n]) => `<a href="${sl}.html">${ru ? 'глава' : 'chapter'} ${n}</a>`).join(', ')}.</p>`;
  $('plS').textContent = c.sub;
  // the overview: every compiler × every stage
  $('ov').innerHTML = `<thead><tr><th></th>${STAGES.map((s, i) => `<th title="${esc(s)}">${i + 1}</th>`).join('')}</tr></thead><tbody>${CC.map((cc, k) => `<tr class="${k === cur ? 'on' : ''}" data-k="${k}"><th scope="row">${esc(cc.name)}</th>${cc.st.map((x, i) => `<td class="${x[0]}${x[3] && !hid(cc.k, i) ? ' hl' : ''}${i === stage ? ' cs' : ''}" title="${esc(STAGES[i] + ': ' + x[1] + ' (' + OWN[x[0]] + ')')}"><span class="vh">${esc(OWN[x[0]])}</span>${x[3] && hid(cc.k, i) ? `<span class="vh">, ${QT}</span><b class="q" aria-hidden="true">?</b>` : ''}</td>`).join('')}</tr>`).join('')}</tbody>`;
}
// a link to #torch-compile (chapter 2 has one) opens the map on torch.compile's pipeline
if (location.hash === '#torch-compile') cur = CC.findIndex(c => c.k === 'inductor');
seg($('pk'), CC.map(c => esc(c.name)), cur, i => { cur = i; safe(hero); });
// the cards are drawn anew on every pick: the focus goes back to the card that was pressed
$('pl').addEventListener('click', e => { const b = e.target.closest('[data-i]'); if (b) { stage = +b.dataset.i; safe(hero); $('pl').querySelector(`[data-i="${stage}"]`)?.focus(); } });
document.addEventListener('predicted', e => { if (e.detail === 'p-mm') safe(hero); });
$('ov').addEventListener('click', e => { const r = e.target.closest('tr[data-k]'); if (!r) return; cur = +r.dataset.k; [...$('pk').children].forEach((b, k) => { b.classList.toggle('on', k === cur); b.setAttribute('aria-pressed', k === cur); }); safe(hero); });
safe(hero);

/* ---------------- the toy compiler through the same stages ---------------- */
const TOYP = [
`input x[64, 128]
param W[128, 256]
param b[256]
h = relu(x @ W + b)
y = softmax(h, axis=1)
output y`,
`input x[64, 256]
param g[256]
param s[256]
mu = mean(x, axis=1)
d = x - mu
v = mean(d * d, axis=1)
y = d / sqrt(v + 0.00001) * g + s
output y`,
`input q[64, 32]
input k[64, 32]
input v[64, 32]
p = softmax(q @ k.T * 0.17677, axis=1)
o = p @ v
output o`];
// a graph figure as tall as its rows need: a long chain is not squeezed, a short one leaves no empty field
function fitFig(fig, g) { const h = Math.max(260, TC.layout(g).rows * 52 + 40) + 'px'; if (fig.style.height !== h) { fig.style.height = h; fig.style.minHeight = h; } }
let tsP = 0, tsS = 1;
const TSN = ru ? ['Перцептрон', 'Нормализация слоя', 'Голова внимания'] : ['A dense layer', 'Layer norm', 'An attention head'];
seg($('tsP'), TSN, 0, i => { tsP = i; safe(toyStage); });
seg($('tsS'), STAGES.map((s, i) => `${i + 1}`), tsS, i => { tsS = i; safe(toyStage); });
function toyStage() {
  const src = TOYP[tsP], g0 = TC.compile(src), st = TC.pipeline(g0), last = st[st.length - 1].g;
  const pre = st[st.length - 2].g;
  let txt = '', lang = 'mlir', cap = '', g = g0, opt = {};
  switch (tsS) {
    case 0: txt = src; lang = 'toy'; cap = ru ? 'Захват: программа уже записана на игрушечном языке. Из Python её захватывает трассировщик главы 2.' : 'Capture: the program is already written in the toy language. Chapter 2\'s tracer captures the same graphs from Python.'; break;
    case 1: txt = TC.toText(g0); cap = ru ? 'Графовый IR: узлы в форме SSA, у каждого форма (разбор и построение графа, глава 3).' : 'Graph IR: nodes in SSA form, each with a shape (the parser and the graph builder, chapter 3).'; break;
    case 2: g = pre; txt = st.slice(1, -1).map(s => `// ${s.name}: ${s.log.length ? s.log.join('; ') : (ru ? 'без изменений' : 'no change')}`).join('\n') + '\n' + TC.toText(pre); cap = ru ? 'Проходы по графу: fold, simplify, cse, dce, decompose (глава 4).' : 'Graph passes: fold, simplify, cse, dce, decompose (chapter 4).'; break;
    case 3: g = last; txt = TC.toText(last, {groups: true}); { const k = TC.kernels(last).length; cap = (ru ? 'Слияние: ' : 'Fusion: ') + k + (ru ? ` ${pl(k, 'ядро', 'ядра', 'ядер')} вместо ` : ' kernels instead of ') + TC.kernels(TC.unfused(pre)).length + (ru ? ' (глава 5).' : ' (chapter 5).'); } break;
    case 4: { g = last; const js = TC.codegenJS(last); txt = js.split('\n').slice(0, 40).join('\n'); lang = 'js'; cap = ru ? 'IR циклов: у игрушечного компилятора это сразу циклы на JavaScript, одно гнездо на ядро. Главы 6–7 преобразуют такие гнёзда.' : 'Loop IR: the toy compiler goes straight to loops in JavaScript, one nest per kernel. Chapters 6–7 transform such nests.'; break; }
    case 5: { g = last; const c = TC.cost(last); txt = c.per.map((k, i) => `kernel ${i + 1}: ${k.kind}, ${nf(k.flops)} FLOPs, ${nf(k.bytes)} bytes`).join('\n'); cap = ru ? 'Подбор: генератор игрушечного компилятора использует фиксированный порядок циклов. Поиск главы 12 начинается с модели стоимости, показанной выше.' : 'Tuning: the toy compiler\'s generator uses fixed loop orders. Chapter 12\'s search starts from the cost model shown above.'; break; }
    case 6: g = last; txt = TC.codegenC(last).split('\n').slice(0, 44).join('\n'); lang = 'c'; cap = ru ? 'Код: C от бэкенда C игрушечного компилятора (главы 10–11 — векторизация и GPU).' : 'Code: C from the toy compiler\'s C back end (chapters 10–11 for vectors and GPUs).'; break;
    case 7: { g = last; const p = TC.plan(last); txt = Object.entries(p.assign).map(([v, b]) => `${TC.label(last, +v).padEnd(8)} -> buffer ${b}`).join('\n') + `\n// ${p.buffers.length} buffers, ${nf(p.planned)} bytes (${nf(p.naive)} without reuse)`; cap = ru ? 'Среда выполнения: план буферов игрушечного компилятора (глава 13) и код хоста (глава 16).' : 'Runtime: the toy compiler\'s buffer plan (chapter 13) and host code (chapter 16).'; break; }
  }
  $('tsO').dataset.hl = lang; $('tsO').textContent = txt;
  $('tsC').textContent = cap;
  fitFig($('tsF'), g); TC.draw($('tsG'), g, opt);
}
safe(toyStage);

/* ---------------- one graph, five spellings ---------------- */
const SP = ['toy SSA', 'FX', 'jaxpr', 'StableHLO', 'Relax', 'ONNX'];
let spP = 0, spI = 3;
seg($('spP'), TSN, 0, i => { spP = i; safe(spell); });
seg($('spS'), SP, spI, i => { spI = i; safe(spell); });
const T = s => `tensor<${s.length ? s.join('x') + 'x' : ''}f32>`;
const JX = s => `f32[${s.join(',')}]`;
const PY = s => `(${s.join(', ')}${s.length === 1 ? ',' : ''})`;
function names(g) { const nm = {}, used = {}; g.nodes.forEach(n => { let b = n.name || (n.op === 'const' ? null : n.op); if (!b) return; b = b.replace(/\W/g, '_'); used[b] = (used[b] || 0) + 1; nm[n.id] = used[b] > 1 ? `${b}_${used[b] - 1}` : b; }); return nm; }
const isIn = n => n.op === 'input' || n.op === 'param';
function spellFX(g) {
  const nm = names(g), U = g.nodes.map(() => 0); g.nodes.forEach(n => n.args.forEach(a => { U[a]++; }));
  const F = {add: 'operator.add', sub: 'operator.sub', mul: 'operator.mul', div: 'operator.truediv', matmul: 'torch.matmul', relu: 'torch.relu', exp: 'torch.exp', log: 'torch.log', tanh: 'torch.tanh', sigmoid: 'torch.sigmoid', sqrt: 'torch.sqrt', gelu: 'torch._C._nn.gelu', neg: 'operator.neg'};
  const arg = a => g.nodes[a].op === 'const' ? String(g.nodes[a].value) : '%' + nm[a];
  const L = ['graph():'];
  for (const n of g.nodes) {
    if (n.op === 'const') continue;
    const h = `    %${nm[n.id]} : [num_users=${U[n.id] + (g.outputs.includes(n.id) ? 1 : 0)}] = `;
    if (isIn(n)) L.push(h + `placeholder[target=${n.name}]`);
    else if (n.op === 'transpose') L.push(h + `call_method[target=t](args = (${arg(n.args[0])},), kwargs = {})`);
    else if (['sum', 'max', 'mean'].includes(n.op)) L.push(h + `call_method[target=${n.op === 'max' ? 'amax' : n.op}](args = (${arg(n.args[0])},), kwargs = {dim: ${n.axis}, keepdim: True})`);
    else if (n.op === 'softmax') L.push(h + `call_function[target=torch.softmax](args = (${arg(n.args[0])},), kwargs = {dim: ${n.axis}})`);
    else L.push(h + `call_function[target=${F[n.op]}](args = (${n.args.map(arg).join(', ')}), kwargs = {})`);
  }
  L.push(`    return ${g.outputs.length === 1 ? '%' + nm[g.outputs[0]] : '(' + g.outputs.map(o => '%' + nm[o]).join(', ') + ')'}`);
  return L.join('\n');
}
function spellJaxpr(g) {
  let k = 0; const v = {}; const nv = () => { let s = '', x = k++; do { s = String.fromCharCode(97 + x % 26) + s; x = Math.floor(x / 26) - 1; } while (x >= 0); return s; };
  const ins = g.nodes.filter(isIn).map(n => { v[n.id] = nv(); return `${v[n.id]}:${JX(n.shape)}`; });
  const L = [], arg = a => g.nodes[a].op === 'const' ? `${g.nodes[a].value}` : v[a];
  const bc = (a, S) => { const s = g.nodes[a].shape; if (g.nodes[a].op === 'const' || s.join() === S.join()) return arg(a); const t = nv(); L.push(`    ${t}:${JX(S)} = broadcast_in_dim[broadcast_dimensions=(${s.map((_, i) => S.length - s.length + i).join(', ')}${s.length === 1 ? ',' : ''}) shape=${PY(S)}] ${arg(a)}`); return t; };
  const P = {add: 'add', sub: 'sub', mul: 'mul', div: 'div', relu: null, exp: 'exp', log: 'log', tanh: 'tanh', sigmoid: 'logistic', sqrt: 'sqrt', neg: 'neg'};
  for (const n of g.nodes) {
    if (n.op === 'const' || isIn(n)) continue;
    const o = v[n.id] = nv(), S = n.shape, ty = `${o}:${JX(S)}`;
    if (n.op === 'matmul') L.push(`    ${ty} = dot_general[dimension_numbers=(([1], [0]), ([], []))] ${arg(n.args[0])} ${arg(n.args[1])}`);
    else if (n.op === 'relu') L.push(`    ${ty} = max ${arg(n.args[0])} 0.0`);
    else if (n.op === 'gelu') L.push(`    ${ty} = jit[name=gelu jaxpr={ … }] ${arg(n.args[0])}`);
    else if (n.op === 'transpose') L.push(`    ${ty} = transpose[permutation=(1, 0)] ${arg(n.args[0])}`);
    else if (['sum', 'max', 'mean'].includes(n.op)) { const r = nv(), rs = g.nodes[n.args[0]].shape.filter((_, i) => i !== n.axis); L.push(`    ${r}:${JX(rs)} = reduce_${n.op === 'mean' ? 'sum' : n.op}[axes=(${n.axis},)] ${arg(n.args[0])}`); L.push(`    ${ty} = broadcast_in_dim[broadcast_dimensions=(${n.axis === 0 ? 1 : 0},) shape=${PY(S)}] ${r}`); if (n.op === 'mean') { const m = nv(); L.push(`    ${m}:${JX(S)} = div ${o} ${g.nodes[n.args[0]].shape[n.axis]}.0`); v[n.id] = m; } }
    else if (n.op === 'softmax') L.push(`    ${ty} = jit[name=_softmax jaxpr={ … }] ${arg(n.args[0])}`);
    else L.push(`    ${ty} = ${P[n.op]} ${n.args.map(a => bc(a, S)).join(' ')}`);
  }
  return `{ lambda ; ${ins.join(' ')}. let\n${L.join('\n')}\n  in (${g.outputs.map(o => v[o]).join(', ')},) }`;
}
function spellSHLO(g) {
  let k = 0; const v = {}, L = [];
  const ins = g.nodes.filter(isIn).map((n, i) => { v[n.id] = `%arg${i}`; return `${v[n.id]}: ${T(n.shape)}`; });
  const nx = () => `%${k++}`;
  const fe = x => { if (!isFinite(x)) return x < 0 ? '0xFF800000' : '0x7F800000'; const [m, e] = Number(x).toExponential(6).split('e'); return `${m}e${e[0] === '-' ? '-' : '+'}${e.replace(/^[+-]/, '').padStart(2, '0')}`; };
  const cst = (val, S) => { const c = nx(); L.push(`  ${c} = stablehlo.constant dense<${fe(val)}> : ${T(S)}`); return c; };
  const bc = (a, S) => { const n = g.nodes[a]; if (n.op === 'const') return cst(n.value, S); const s = n.shape; if (s.join() === S.join()) return v[a]; const o = nx(); const dims = s.map((_, i) => S.length - s.length + i).filter((d, i) => s[i] !== 1 || S[d] === 1); L.push(`  ${o} = stablehlo.broadcast_in_dim ${v[a]}, dims = [${s.length === S.length ? s.map((_, i) => i).join(', ') : dims.join(', ')}] : (${T(s)}) -> ${T(S)}`); return o; };
  const E = {add: 'add', sub: 'subtract', mul: 'multiply', div: 'divide', exp: 'exponential', log: 'log', tanh: 'tanh', sigmoid: 'logistic', sqrt: 'sqrt', neg: 'negate'};
  for (const n of g.nodes) {
    if (n.op === 'const' || isIn(n)) continue;
    const S = n.shape;
    if (n.op === 'matmul') { const o = nx(); L.push(`  ${o} = stablehlo.dot_general ${v[n.args[0]]}, ${v[n.args[1]]}, contracting_dims = [1] x [0] : (${T(g.nodes[n.args[0]].shape)}, ${T(g.nodes[n.args[1]].shape)}) -> ${T(S)}`); v[n.id] = o; }
    else if (n.op === 'relu') { const z = cst(0, S), o = nx(); L.push(`  ${o} = stablehlo.maximum ${v[n.args[0]]}, ${z} : ${T(S)}`); v[n.id] = o; }
    else if (n.op === 'transpose') { const o = nx(); L.push(`  ${o} = stablehlo.transpose ${v[n.args[0]]}, dims = [1, 0] : (${T(g.nodes[n.args[0]].shape)}) -> ${T(S)}`); v[n.id] = o; }
    else if (['sum', 'max', 'mean'].includes(n.op)) {
      const a = g.nodes[n.args[0]], rs = a.shape.filter((_, i) => i !== n.axis), init = cst(n.op === 'max' ? -Infinity : 0, []), o = nx();
      L.push(`  ${o} = stablehlo.reduce(${v[n.args[0]]} init: ${init}) applies stablehlo.${n.op === 'max' ? 'maximum' : 'add'} across dimensions = [${n.axis}] : (${T(a.shape)}, ${T([])}) -> ${T(rs)}`);
      const r = nx(); L.push(`  ${r} = stablehlo.reshape ${o} : (${T(rs)}) -> ${T(S)}`); v[n.id] = r;
      if (n.op === 'mean') { const c = cst(a.shape[n.axis], S), m = nx(); L.push(`  ${m} = stablehlo.divide ${r}, ${c} : ${T(S)}`); v[n.id] = m; }
    }
    else if (n.op === 'softmax' || n.op === 'gelu') { const o = nx(); L.push(`  ${o} = call @${n.op}(${v[n.args[0]]}) : (${T(S)}) -> ${T(S)}   // ${ru ? 'в StableHLO нет такой операции: фреймворк раскладывает её до передачи' : 'StableHLO has no such op: the framework decomposes it first'}`); v[n.id] = o; }
    else { const args = n.args.map(a => bc(a, S)), o = nx(); L.push(`  ${o} = stablehlo.${E[n.op]} ${args.join(', ')} : ${T(S)}`); v[n.id] = o; }
  }
  return `func.func @main(${ins.join(', ')}) -> ${g.outputs.length === 1 ? T(g.nodes[g.outputs[0]].shape) : '(' + g.outputs.map(o => T(g.nodes[o].shape)).join(', ') + ')'} {\n${L.join('\n')}\n  return ${g.outputs.map(o => v[o]).join(', ')} : ${g.outputs.map(o => T(g.nodes[o].shape)).join(', ')}\n}`;
}
function spellRelax(g) {
  const nm = {}; let k = 0;
  const RT = s => `R.Tensor((${s.join(', ')}${s.length === 1 ? ',' : ''}), dtype="float32")`;
  const ins = g.nodes.filter(isIn).map(n => { nm[n.id] = n.name; return `${n.name}: ${RT(n.shape)}`; });
  const F = {add: 'R.add', sub: 'R.subtract', mul: 'R.multiply', div: 'R.divide', matmul: 'R.matmul', relu: 'R.nn.relu', exp: 'R.exp', log: 'R.log', tanh: 'R.tanh', sigmoid: 'R.sigmoid', sqrt: 'R.sqrt', gelu: 'R.nn.gelu_tanh', neg: 'R.negative'};
  const arg = a => g.nodes[a].op === 'const' ? `R.const(${g.nodes[a].value}, "float32")` : nm[a];
  const L = [];
  for (const n of g.nodes) {
    if (n.op === 'const' || isIn(n)) continue;
    const o = nm[n.id] = g.outputs.includes(n.id) ? 'gv' + (g.outputs.indexOf(n.id) || '') : 'lv' + (k++ || '');
    let e;
    if (n.op === 'transpose') e = `R.permute_dims(${arg(n.args[0])}, axes=[1, 0])`;
    else if (['sum', 'max', 'mean'].includes(n.op)) e = `R.${n.op}(${arg(n.args[0])}, axis=[${n.axis}], keepdims=True)`;
    else if (n.op === 'softmax') e = `R.nn.softmax(${arg(n.args[0])}, axis=${n.axis})`;
    else e = `${F[n.op]}(${n.args.map(arg).join(', ')})`;
    L.push(`            ${o}: ${RT(n.shape)} = ${e}`);
  }
  return `@I.ir_module\nclass Module:\n    @R.function\n    def main(${ins.join(', ')}):\n        with R.dataflow():\n${L.join('\n')}\n            R.output(${g.outputs.map(o => nm[o]).join(', ')})\n        return ${g.outputs.map(o => nm[o]).join(', ')}`;
}
function spellONNX(g) {
  const nm = {}; let k = 0;
  const ty = s => `float[${s.join(',')}]`;
  g.nodes.filter(isIn).forEach(n => { nm[n.id] = n.name; });
  const O = {add: 'Add', sub: 'Sub', mul: 'Mul', div: 'Div', matmul: 'MatMul', relu: 'Relu', exp: 'Exp', log: 'Log', tanh: 'Tanh', sigmoid: 'Sigmoid', sqrt: 'Sqrt', gelu: 'Gelu', neg: 'Neg', transpose: 'Transpose', softmax: 'Softmax'};
  const L = [], arg = a => { const n = g.nodes[a]; if (n.op !== 'const') return nm[a]; const c = `c${k++}`; L.push(`   ${c} = Constant <value_float = ${n.value}> ()`); return c; };
  for (const n of g.nodes) {
    if (n.op === 'const' || isIn(n)) continue;
    const o = nm[n.id] = g.outputs.includes(n.id) ? (n.name || 'y') : (n.name || `t${k++}`);
    if (['sum', 'max', 'mean'].includes(n.op)) { const ax = `ax${k++}`; L.push(`   ${ax} = Constant <value_ints = [${n.axis}]> ()`); L.push(`   ${o} = Reduce${{sum: 'Sum', max: 'Max', mean: 'Mean'}[n.op]} <keepdims = 1> (${arg(n.args[0])}, ${ax})`); }
    else if (n.op === 'softmax') L.push(`   ${o} = Softmax <axis = ${n.axis}> (${arg(n.args[0])})`);
    else if (n.op === 'gelu') L.push(`   ${o} = Gelu <approximate = "tanh"> (${arg(n.args[0])})`);
    else if (n.op === 'transpose') L.push(`   ${o} = Transpose <perm = [1, 0]> (${arg(n.args[0])})`);
    else { const as = n.args.map(arg); L.push(`   ${o} = ${O[n.op]} (${as.join(', ')})`); }
  }
  const ins = g.nodes.filter(isIn).map(n => `${ty(n.shape)} ${n.name}`), outs = g.outputs.map(o => `${ty(g.nodes[o].shape)} ${nm[o]}`);
  return `<ir_version: 10, opset_import: ["" : 20]>\nmodel (${ins.join(', ')}) => (${outs.join(', ')}) {\n${L.join('\n')}\n}`;
}
const SPF = [g => TC.toText(g), spellFX, spellJaxpr, spellSHLO, spellRelax, spellONNX];
const SPL = ['mlir', 'python', 'python', 'mlir', 'python', 'c'];
const SPC = ru ? [
  'SSA-текст игрушечного компилятора в формате курса.',
  'FX (torch.fx): граф с узлами placeholder, call_function, call_method и output; так печатает Graph. Формат строк по образцу документации torch.fx.',
  'jaxpr: функция над переменными с типами; операции — примитивы JAX (dot_general, broadcast_in_dim, reduce_sum). Составные функции вроде softmax видны как вложенные вызовы jit (в более старых версиях JAX они печатались как pjit).',
  'StableHLO: функции MLIR над tensor<…>. Расширение форм (broadcasting) явное (broadcast_in_dim), редукция — операция с телом. Ни softmax, ни GELU в наборе операций нет.',
  'Relax (TVMScript): связывания внутри блока dataflow с аннотациями R.Tensor. LegalizeOps потом понизит каждый вызов до TensorIR.',
  'ONNX в текстовом синтаксисе onnx.parser: узлы операторов из набора opset 20, оси редукций — входы-константы.'] : [
  'The toy compiler\'s SSA text, in the format this course uses.',
  'FX (torch.fx): a graph of placeholder, call_function, call_method and output nodes, as Graph prints it. The line format follows the torch.fx documentation.',
  'jaxpr: a function over typed variables whose operations are JAX primitives (dot_general, broadcast_in_dim, reduce_sum). Composite functions such as softmax show up as nested jit calls (printed as pjit by older JAX versions).',
  'StableHLO: MLIR functions over tensor<…>. Broadcasting is explicit (broadcast_in_dim) and a reduction is an operation with a body. Neither softmax nor GELU is in its operation set.',
  'Relax (TVMScript): bindings inside a dataflow block, annotated with R.Tensor. LegalizeOps later lowers each call to TensorIR.',
  'ONNX in the onnx.parser text syntax: operator nodes from opset 20, with reduction axes passed as constant inputs.'];
function spell() {
  const g = TC.compile(TOYP[spP]);
  $('spO').dataset.hl = SPL[spI]; $('spO').textContent = SPF[spI](g);
  $('spC').textContent = SPC[spI];
}
safe(spell);

/* ---------------- partitioning: accelerator and fallback ---------------- */
const PAROPS = ['matmul', 'add', 'sub', 'mul', 'div', 'relu', 'exp', 'sqrt', 'sum', 'max', 'mean', 'softmax', 'transpose'];
const PARDEV = ru ? [['Только умножение (библиотека)', ['matmul']], ['Умножение и поэлементные', ['matmul', 'add', 'sub', 'mul', 'div', 'relu', 'exp', 'sqrt']], ['Всё, кроме редукций', ['matmul', 'add', 'sub', 'mul', 'div', 'relu', 'exp', 'sqrt', 'transpose', 'softmax']], ['Всё', PAROPS]]
  : [['Matmul only (a library)', ['matmul']], ['Matmul and elementwise', ['matmul', 'add', 'sub', 'mul', 'div', 'relu', 'exp', 'sqrt']], ['All but reductions', ['matmul', 'add', 'sub', 'mul', 'div', 'relu', 'exp', 'sqrt', 'transpose', 'softmax']], ['Everything', PAROPS]];
let paP = 1, paSup = new Set(PARDEV[1][1]);
seg($('paP'), TSN, paP, i => { paP = i; safe(partition); });
seg($('paD'), PARDEV.map(d => d[0]), 1, i => { paSup = new Set(PARDEV[i][1]); paChecks(); safe(partition); });
function paChecks() { $('paO').innerHTML = PAROPS.map(o => `<label class="op"><input type="checkbox" data-o="${o}"${paSup.has(o) ? ' checked' : ''}> <code>${o}</code></label>`).join(''); }
$('paO').addEventListener('change', e => { const c = e.target.closest('input'); if (!c) return; c.checked ? paSup.add(c.dataset.o) : paSup.delete(c.dataset.o); safe(partition); });
paChecks();
/* greedy partitioning in topological order: a supported node joins the partition of its supported
   producers when they are all in one partition and joining cannot make a cycle through the host */
function partition() {
  const g = TC.dce(TC.compile(TOYP[paP])).g, N = g.nodes.length;
  const reach = g.nodes.map(() => new Set());   // partitions each node depends on
  const part = Array(N).fill(null);
  let np = 0;
  for (const n of g.nodes) {
    n.args.forEach(a => { reach[a].forEach(p => reach[n.id].add(p)); if (part[a] !== null) reach[n.id].add(part[a]); });
    if (n.op === 'input' || n.op === 'param' || n.op === 'const' || !paSup.has(n.op)) continue;
    const ps = [...new Set(n.args.map(a => part[a]).filter(p => p !== null))];
    const viaHost = p => n.args.some(a => part[a] === null && g.nodes[a].op !== 'input' && g.nodes[a].op !== 'param' && g.nodes[a].op !== 'const' && reach[a].has(p));
    if (ps.length === 1 && !viaHost(ps[0])) part[n.id] = ps[0]; else part[n.id] = np++;
  }
  const g2 = {nodes: g.nodes.map(n => ({...n, group: part[n.id]})), outputs: g.outputs};
  const host = g.nodes.filter(n => !['input', 'param', 'const'].includes(n.op) && part[n.id] === null);
  // tensors crossing between the device and the host (inputs start on the host)
  let cross = 0, bytes = 0;
  for (const n of g.nodes) for (const a of new Set(n.args)) {
    const an = g.nodes[a]; if (an.op === 'const') continue;
    const from = part[a] === null ? 'h' : 'd', to = part[n.id] === null ? 'h' : 'd';
    if (n.op === 'input' || n.op === 'param') continue;
    if (from !== to || (from === 'd' && part[a] !== part[n.id])) { cross++; bytes += 4 * TC.size(an.shape); }
  }
  const counts = {};
  for (let p = 0; p < np; p++) counts[p] = g.nodes.filter(n => part[n.id] === p).length;
  fitFig($('paF'), g2); TC.draw($('paG'), g2, {ghost: host.map(n => n.id), kernelNumbers: false});
  $('paK').innerHTML = [[np, ru ? 'подграфов на ускорителе' : 'subgraphs on the accelerator'], [host.length, ru ? 'операций на запасном пути' : 'operations on the fallback'], [cross, ru ? 'передач тензоров через границу (со входами)' : 'tensors crossing a boundary (inputs included)'], [nf(bytes), ru ? 'байт через границы' : 'bytes across boundaries']].map(([v, l]) => `<div><b>${v}</b>${l}</div>`).join('');
  $('paC').textContent = ru ? `Цвет и рамка — подграфы, отданные ускорителю (каждый, слитый внутри, стал бы одним вызовом); пунктир — операции, оставшиеся на запасном пути. ${np > 1 ? 'Чем больше подграфов, тем больше передач данных между ними.' : ''}` : `Colour and frames: subgraphs handed to the accelerator (each, fused inside, would be one call); dashed: operations left on the fallback. ${np > 1 ? 'The more subgraphs, the more hand-overs between them.' : ''}`;
}
safe(partition);

/* ---------------- the comparison table, with filters ---------------- */
const Y = 'yes', P = 'part', N = 'no', U = 'unk';
const TG = ru ? {nvidia: 'GPU NVIDIA', amd: 'GPU AMD', cpu: 'процессоры', apple: 'Apple', mobile: 'мобильные', tpu: 'TPU', web: 'браузер', other: 'другие ускорители'} : {nvidia: 'NVIDIA GPU', amd: 'AMD GPU', cpu: 'CPUs', apple: 'Apple', mobile: 'mobile', tpu: 'TPU', web: 'browser', other: 'other accelerators'};
// ik: which of the three model sources a tool reads (the Input filter); triton, halide, mlir and toyc read none of them
const INP = {torch: 'PyTorch', jax: 'JAX', onnx: 'ONNX'};
const CMP = {
  xla: {ik: ['jax', 'torch'], in: D('JAX, TF, PyTorch/XLA', 'JAX, TF, PyTorch/XLA'), dyn: [P, D('static per compilation; jax.export can serialise shape-polymorphic programs', 'статичны в каждой компиляции; jax.export умеет сериализовать программы с полиморфными формами')], train: [Y, D('JAX differentiates, XLA compiles both passes', 'JAX дифференцирует, XLA компилирует оба прохода')], tg: ['cpu', 'nvidia', 'amd', 'tpu'], tune: [P, D('GEMM and convolution choices on GPU', 'выбор GEMM и свёрток на GPU')], aot: [Y, D('serialised executables, jax.export', 'сериализованные модули, jax.export')]},
  tvm: {ik: ['torch', 'onnx'], in: D('PyTorch export, ONNX, …', 'экспорт PyTorch, ONNX, …'), dyn: [Y, D('symbolic shapes in Relax', 'символьные формы в Relax')], train: [P, D('mainly inference', 'в основном инференс')], tg: ['cpu', 'nvidia', 'amd', 'apple', 'mobile', 'web', 'other'], tune: [Y, 'MetaSchedule'], aot: [Y, D('exported libraries', 'экспортированные библиотеки')]},
  inductor: {ik: ['torch'], in: 'PyTorch', dyn: [Y, D('symbolic sizes behind guards', 'символьные размеры под охранными условиями')], train: [Y, 'AOTAutograd'], tg: ['nvidia', 'amd', 'cpu', 'other'], tune: [P, 'max-autotune'], aot: [P, 'AOTInductor']},
  iree: {ik: ['jax', 'torch', 'onnx'], in: D('StableHLO, torch, ONNX, TOSA', 'StableHLO, torch, ONNX, TOSA'), dyn: [Y, D('dynamic dimensions in tensors', 'динамические измерения тензоров')], train: [P, D('mainly inference', 'в основном инференс')], tg: ['cpu', 'nvidia', 'amd', 'apple', 'mobile', 'web', 'other'], tgN: {other: D('other accelerators (HAL drivers)', 'другие ускорители (драйверы HAL)')}, tune: [P, D('heuristics; tuning specs', 'эвристики; спецификации настройки')], aot: [Y, D('compiled modules, small runtime', 'скомпилированные модули, малая среда')]},
  triton: {ik: [], in: D('kernels in Python', 'ядра на Python'), dyn: [P, D('sizes are run-time arguments, block sizes compile-time', 'размеры — аргументы времени выполнения, размеры блоков — компиляции')], train: [Y, D('kernels for either pass', 'ядра для любого прохода')], tg: ['nvidia', 'amd', 'other'], tune: [Y, '@triton.autotune'], aot: [P, D('JIT; needs a host program', 'JIT; нужна программа хоста')]},
  ort: {ik: ['onnx', 'torch'], in: D('ONNX; PyTorch through ONNX export', 'ONNX; PyTorch через экспорт в ONNX'), dyn: [Y, D('symbolic dimensions in ONNX', 'символьные измерения в ONNX')], train: [P, D('a separate training package', 'отдельный пакет для обучения')], tg: ['cpu', 'nvidia', 'amd', 'apple', 'mobile', 'web', 'other'], tune: [P, D('opt-in kernel tuning (TunableOp) on some GPU providers', 'настройка ядер по запросу (TunableOp) у некоторых GPU-провайдеров')], aot: [Y, D('C, C++, C#, Java APIs', 'API для C, C++, C#, Java')]},
  trt: {ik: ['onnx', 'torch'], in: D('ONNX, Torch-TensorRT', 'ONNX, Torch-TensorRT'), dyn: [P, D('optimisation profiles (min, opt, max)', 'профили оптимизации (min, opt, max)')], train: [N, D('inference only', 'только инференс')], tg: ['nvidia'], tune: [Y, D('tactic timing at build', 'замер тактик при сборке')], aot: [Y, D('serialised engines', 'сериализованные движки')]},
  halide: {ik: [], in: D('Halide programs', 'программы на Halide'), dyn: [Y, D('buffer sizes are parameters', 'размеры буферов — параметры')], train: [N, '—'], tg: ['cpu', 'nvidia', 'apple', 'mobile', 'web', 'other'], tune: [P, D('autoschedulers', 'автопланировщики')], aot: [Y, D('AOT generators', 'генераторы AOT')]},
  mlir: {ik: [], in: D('dialects', 'диалекты'), dyn: [Y, D('dynamic dimensions, written ? in tensor types', 'динамические измерения, в типах тензоров они записываются как ?')], train: [N, D('not by itself: left to the compilers built on it', 'не сам по себе: это дело компиляторов, построенных на нём')], tg: ['any'], tune: [P, D('transform scripts', 'скрипты transform')], aot: [N, D('not by itself: left to the compilers built on it', 'не сам по себе: это дело компиляторов, построенных на нём')]},
  // Mojo / MAX is on the map above but not in this table: its documentation does not answer these questions
  toyc: {ik: [], in: D('toy language', 'игрушечный язык'), dyn: [N, D('static shapes', 'статичные формы')], train: [N, D('forward only', 'только прямой проход')], tg: ['cpu', 'web'], tune: [P, D('chapter 12', 'глава 12')], aot: [P, D('emitted C', 'порождённый C')]},
};
const CRIT = ru ? {in: 'Вход', dyn: 'Динамические формы', train: 'Обучение', tg: 'Цели', tune: 'Автотюнинг', aot: 'Без Python при выполнении'} : {in: 'Input', dyn: 'Dynamic shapes', train: 'Training', tg: 'Targets', tune: 'Autotuning', aot: 'No Python at run time'};
const ANY = ru ? 'любые, через back end, который пишете вы' : 'any, through a back end you write';
const flt = {dyn: false, train: false, tune: false, aot: false, tg: '', in: ''};
function filters() {
  $('cfF').innerHTML = ['dyn', 'train', 'tune', 'aot'].map(k => `<label class="chk"><input type="checkbox" data-k="${k}"${flt[k] ? ' checked' : ''}> ${CRIT[k]}</label>`).join('') +
    `<label class="chk">${CRIT.in} <select id="cfI"><option value="">${ru ? 'любой' : 'any'}</option>${Object.entries(INP).map(([k, v]) => `<option value="${k}"${flt.in === k ? ' selected' : ''}>${v}</option>`).join('')}</select></label>` +
    `<label class="chk">${CRIT.tg} <select id="cfT"><option value="">${ru ? 'любые' : 'any'}</option>${Object.entries(TG).map(([k, v]) => `<option value="${k}"${flt.tg === k ? ' selected' : ''}>${v}</option>`).join('')}</select></label>`;
}
$('cfF').addEventListener('change', e => { const c = e.target.closest('input,select'); if (!c) return; if (c.id === 'cfT') flt.tg = c.value; else if (c.id === 'cfI') flt.in = c.value; else flt[c.dataset.k] = c.checked; safe(table); });
const fails = (k) => { const c = CMP[k], f = []; ['dyn', 'train', 'tune', 'aot'].forEach(x => { if (flt[x] && c[x][0] !== Y && c[x][0] !== P) f.push(x); }); if (flt.tg && !c.tg.includes(flt.tg) && !c.tg.includes('any')) f.push('tg'); if (flt.in && !c.ik.includes(flt.in)) f.push('in'); return f; };
// a tool that passes a selected filter only with ◐ (or, for a listed target, only through a back end of your own) passes
// with conditions; for "other accelerators" writing that back end is the job itself, so it is no condition there
const conds = (k) => { const c = CMP[k]; return ['dyn', 'train', 'tune', 'aot'].some(x => flt[x] && c[x][0] === P) || (!!flt.tg && flt.tg !== 'other' && !c.tg.includes(flt.tg) && c.tg.includes('any')); };
/* the verdict line, the same under the table and under a scenario: the tools the filters leave, those with ◐ apart */
function verdict() {
  const left = CC.filter(c => CMP[c.k] && !fails(c.k).length), full = left.filter(c => !conds(c.k)), part = left.filter(c => conds(c.k));
  const names = a => a.map(c => esc(c.name)).join(', ');
  return (ru ? 'Этими фильтрами не исключены: ' : 'Not ruled out by these filters: ') + (full.length ? names(full) : (ru ? 'никто' : 'none'))
    + (part.length ? (ru ? '; с оговорками: ' : '; with conditions: ') + names(part) : '') + '.';
}
const MK = {yes: '●', part: '◐', no: '○', unk: '?'};
function table() {
  const th = [ru ? 'Компилятор' : 'Compiler', ru ? 'Вход' : 'Input', CRIT.dyn, CRIT.train, CRIT.tg, CRIT.tune, CRIT.aot];
  const rows = CC.filter(c => CMP[c.k]).map(c => {
    const d = CMP[c.k], f = fails(c.k);
    const cell = (x, lab) => `<td class="${d[x][0]}${f.includes(x) ? ' fail' : ''}" data-l="${lab}"><b>${MK[d[x][0]]}</b> ${esc(d[x][1])}</td>`;
    return `<tr class="${f.length ? 'out' : ''}"><th scope="row">${esc(c.name)}</th><td class="${f.includes('in') ? 'fail' : ''}" data-l="${th[1]}">${esc(d.in)}</td>${cell('dyn', th[2])}${cell('train', th[3])}<td class="${f.includes('tg') ? 'fail' : ''}" data-l="${th[4]}">${d.tg.length ? d.tg.map(t => t === 'any' ? `<span class="tg">${ANY}</span>` : `<span class="tg${t === flt.tg ? ' hi' : ''}">${(d.tgN && d.tgN[t]) || TG[t]}</span>`).join(' ') : '—'}</td>${cell('tune', th[5])}${cell('aot', th[6])}</tr>`;
  });
  $('cfT2').innerHTML = `<thead><tr>${th.map(h => `<th>${h}</th>`).join('')}</tr></thead><tbody>${rows.join('')}</tbody>`;
  $('cfC').innerHTML = verdict();
}
filters(); safe(table);

/* ---------------- which would you choose ---------------- */
const SCN = ru ? [
  ['Ускорить обучение на PyTorch на GPU NVIDIA', {train: true, tg: 'nvidia', in: 'torch'}, ['inductor'], 'torch.compile остаётся в PyTorch, компилирует и прямой, и обратный проход (AOTAutograd), умножения отдаёт cuBLAS, остальное сливает в ядра Triton. Разрывы графа — первое, что стоит проверить (глава 2). Одно горячее ядро, которого нет в библиотеках, можно написать на Triton.'],
  ['Обслуживать модель PyTorch на GPU NVIDIA с минимальной задержкой', {aot: true, tg: 'nvidia', in: 'torch'}, ['trt', 'inductor', 'ort'], 'TensorRT (через Torch-TensorRT или ONNX) подбирает ядра под конкретную GPU и точность при сборке. AOTInductor даёт библиотеку без Python и не выводит из экосистемы PyTorch. ONNX Runtime с провайдером TensorRT подходит, если модель уже в ONNX. Что быстрее для конкретной модели, решает только замер.'],
  ['Обучать модель на JAX на TPU', {train: true, tg: 'tpu', in: 'jax'}, ['xla'], 'Из инструментов этой главы для TPU компилирует только XLA, и JAX понижает до него каждую функцию под jit.'],
  ['Встроить модель в мобильное приложение', {aot: true, tg: 'mobile'}, ['iree', 'tvm', 'ort'], 'Приложению нужны малая среда выполнения и компиляция заранее. Их дают IREE (модуль плюс маленький HAL), TVM (экспортированная библиотека) и ONNX Runtime Mobile. У PyTorch для этого есть ExecuTorch, который принимает программы torch.export.'],
  ['Запускать чужой файл ONNX на любом оборудовании клиента', {tg: '', in: 'onnx'}, ['ort'], 'ONNX Runtime выполняет один граф с провайдером исполнения для каждого вида оборудования, а провайдер для процессора служит запасным путём для того, что провайдер не умеет.'],
  ['Одно слитое ядро, которого нет в библиотеках (новый вариант внимания)', {tg: 'nvidia'}, ['triton', 'inductor'], 'На Triton ядро пишется на уровне блоков, без ручного управления потоками и разделяемой памятью. Внутри PyTorch flex_attention порождает такие ядра Triton из функции, меняющей оценки внимания (глава 14).'],
  ['Компилятор для нового ускорителя', {tg: 'other'}, ['mlir', 'iree', 'tvm'], 'Свой конвейер на MLIR (или плагин цели для IREE) переиспользует всё до уровня циклов и векторов. TVM позволяет добавить цель или подключить свой генератор через BYOC. Для GPU-подобных чипов есть путь через бэкенд Triton.'],
] : [
  ['Speed up PyTorch training on NVIDIA GPUs', {train: true, tg: 'nvidia', in: 'torch'}, ['inductor'], 'torch.compile stays inside PyTorch, compiles the forward and the backward (AOTAutograd), hands matmuls to cuBLAS and fuses the rest into Triton kernels. Graph breaks are the first thing to check (chapter 2). One hot kernel no library has can be written in Triton.'],
  ['Serve a PyTorch model on NVIDIA GPUs at the lowest latency', {aot: true, tg: 'nvidia', in: 'torch'}, ['trt', 'inductor', 'ort'], 'TensorRT (through Torch-TensorRT or ONNX) picks kernels for the exact GPU and precision at build time. AOTInductor gives a library without Python while staying in PyTorch\'s ecosystem. ONNX Runtime with the TensorRT provider fits if the model is already in ONNX. Only a measurement decides which is fastest for a given model.'],
  ['Train a JAX model on TPUs', {train: true, tg: 'tpu', in: 'jax'}, ['xla'], 'Of the tools in this chapter, XLA is the one that compiles for TPUs, and JAX lowers every jitted function to it.'],
  ['Ship a model inside a mobile app', {aot: true, tg: 'mobile'}, ['iree', 'tvm', 'ort'], 'An app needs a small runtime and compilation ahead of time, which IREE (a module plus a small HAL), TVM (an exported library) and ONNX Runtime Mobile provide. PyTorch\'s own route is ExecuTorch, which takes torch.export programs.'],
  ['Run someone else\'s ONNX file on whatever hardware a customer has', {tg: '', in: 'onnx'}, ['ort'], 'ONNX Runtime runs one graph with an execution provider per kind of hardware, and the CPU provider is the fallback for whatever a provider cannot run.'],
  ['One fused kernel no library has (a new attention variant)', {tg: 'nvidia'}, ['triton', 'inductor'], 'In Triton you write the kernel at the level of blocks, without managing threads and shared memory by hand. Inside PyTorch, flex_attention generates such Triton kernels from a function that modifies the attention scores (chapter 14).'],
  ['A compiler for a new accelerator', {tg: 'other'}, ['mlir', 'iree', 'tvm'], 'A pipeline of your own on MLIR (or a target plugin for IREE) reuses everything down to loops and vectors. TVM lets you add a target or plug in your own code generator through BYOC. GPU-like chips have a route through a Triton backend.'],
];
let scI = 0;
seg($('scP'), SCN.map(s => esc(s[0])), 0, i => { scI = i; safe(choose); });
function choose() {
  const [, req, pick, why] = SCN[scI];
  Object.assign(flt, {dyn: false, train: !!req.train, tune: false, aot: !!req.aot, tg: req.tg || '', in: req.in || ''});
  filters(); safe(table);
  $('scO').innerHTML = `<div class="pk">${pick.map((k, i) => `<span class="${i ? '' : 'first'}">${esc(CC.find(c => c.k === k).name)}</span>`).join('')}</div><p>${esc(why)}</p><p class="m">${ru ? 'Ограничения сценария (они же выставлены в таблице выше)' : 'The scenario\'s constraints (also set as the filters of the table above)'}: ${[req.in ? `${CRIT.in}: ${INP[req.in]}` : '', req.train ? CRIT.train : '', req.aot ? CRIT.aot : '', req.tg ? `${CRIT.tg}: ${TG[req.tg]}` : ''].filter(Boolean).join('; ') || '—'}. ${verdict()}</p>`;
}
safe(choose);

/* ---------------- recorded: torch.compile modes ---------------- */
function recorded() {
  const rows = window.G.rec('gpu_compilers', 'modes'), box = $('rcB');
  if (!box) return;
  if (!rows) { box.textContent = ru ? 'Записи gpu_compilers в этой сборке нет, поэтому здесь нет ни столбцов, ни чисел.' : 'The record gpu_compilers is missing from this build, so there are no bars and no numbers here.'; return; }
  const shapes = [...new Set(rows.map(r => `${r.batch}x${r.seq}`))];
  const ok = r => typeof r.steady_us === 'number';
  box.innerHTML = shapes.map(s => {
    const rs = rows.filter(r => `${r.batch}x${r.seq}` === s && ok(r));
    const mx = Math.max(...rs.map(r => r.steady_us)), mc = Math.max(1e-9, ...rs.map(r => typeof r.compile_s === 'number' ? r.compile_s : 0));
    const [b, q] = s.split('x');
    return `<div class="rc"><div class="lbl">${ru ? `пакет ${b} × ${q} ${pl(+q, 'токен', 'токена', 'токенов')}: время вызова` : `batch ${b} × ${q} tokens: time per call`}</div>` + rs.map(r => `<div class="br"><span>${esc(r.mode)}</span><div class="t"><i class="${r.mode === 'eager' ? '' : 'lo'}" style="width:${(r.steady_us / mx * 100).toFixed(1)}%"></i></div><span class="v">${nf(r.steady_us, r.steady_us < 100 ? 1 : 0)} ${ru ? 'мкс' : 'µs'}</span></div>`).join('') +
      `<div class="lbl" style="margin-top:10px">${ru ? 'холодная компиляция' : 'cold compile'}</div>` + rs.filter(r => r.mode !== 'eager').map(r => `<div class="br"><span>${esc(r.mode)}</span><div class="t"><i style="background:var(--y);width:${(r.compile_s / mc * 100).toFixed(1)}%"></i></div><span class="v">${nf(r.compile_s, 1)} ${ru ? 'с' : 's'}</span></div>`).join('') + '</div>';
  }).join('');
  // the prose that quotes the record, computed from it
  const get = (m, s) => rows.find(r => r.mode === m && `${r.batch}x${r.seq}` === s && ok(r));
  const [sm, lg] = [shapes[0], shapes[shapes.length - 1]];
  const sp = (m, s) => { const e = get('eager', s), r = get(m, s); return e && r ? e.steady_us / r.steady_us : null; };
  const d = sp('default', sm), ro = sp('reduce-overhead', sm), ro2 = sp('reduce-overhead', lg), d2 = sp('default', lg);
  const ma = get('max-autotune', sm), de = get('default', sm), diff = Math.max(...rows.filter(ok).map(r => r.max_abs_diff || 0));
  if (d == null || ro == null || !ma || !de) return;
  const x = v => ru ? '×' + nf(v, 2) : nf(v, 2) + '×', xr = v => `в ${nf(v, 2)} раза`;
  // compile time of max-autotune over the default mode, at each recorded shape
  const cr = shapes.map(s => { const a = get('max-autotune', s), b = get('default', s); return a && b ? Math.round(a.compile_s / b.compile_s) : null; }).filter(v => v !== null);
  const lo = Math.min(...cr), hi = Math.max(...cr), crT = lo === hi ? nf(lo) : ru ? `${lo}–${hi}` : `${lo} to ${hi}`;
  $('rcS').innerHTML = ru
    ? `На малой форме режим по умолчанию ${d < 1 ? `медленнее eager (${x(d)})` : d < 1.1 ? `лишь немного быстрее eager (${x(d)})` : `быстрее eager ${xr(d)}`}. Ядра слиты, но вызов по-прежнему состоит из последовательности запусков ядер, и у каждого запуска своя цена на стороне процессора. <code>reduce-overhead</code> воспроизводит их одним CUDA graph и даёт ${x(ro)}. На большой форме, где время занимает работа GPU, тот же режим даёт ${x(ro2)}, а режим по умолчанию — ${x(d2)}. <code>max-autotune</code> компилируется в ${crT} раз дольше режима по умолчанию, потому что замеряет ядра-кандидаты. Как и <code>reduce-overhead</code>, он тоже воспроизводит CUDA graphs (документация PyTorch к <code>torch.compile</code>), так что его время вызова включает и этот выигрыш, а не только подобранные умножения. Наибольшее отличие от eager по всем строкам — ${nf(diff, 4)}, в пределах fp16. Эти числа получены на одном блоке и одной GPU, и на другой модели они могут оказаться другими.`
    : `At the small shape the default mode is ${d < 1 ? `slower than eager (${x(d)})` : d < 1.1 ? `barely faster than eager (${x(d)})` : `${x(d)} as fast as eager`}. Its kernels are fused, but a call is still a sequence of kernel launches, and each launch has a CPU-side cost. <code>reduce-overhead</code> replays them as one CUDA graph and gets ${x(ro)}. At the large shape, where the GPU work dominates, the same mode gets ${x(ro2)} and the default mode ${x(d2)}. <code>max-autotune</code> takes ${crT} times as long as the default mode to compile, because it benchmarks candidate kernels. Like <code>reduce-overhead</code>, it also replays CUDA graphs (the PyTorch documentation of <code>torch.compile</code>), so its time per call includes that gain as well as the tuned matmuls. The largest difference from eager over all rows is ${nf(diff, 4)}, within fp16. These numbers come from one block on one GPU, and another model can come out differently.`;
}
safe(recorded);

const ro = new ResizeObserver(() => { safe(toyStage); safe(partition); });
['tsF', 'paF'].forEach(id => ro.observe($(id)));
}
