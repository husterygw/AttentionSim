    // The caller has initialized all descriptors. Each graph node is one core.
    cudaStream_t stream;
    cudaGraph_t graph;
    cudaGraphExec_t exec;
    auto check = [](cudaError_t rc) {
      if (rc != cudaSuccess) { std::cerr << cudaGetErrorString(rc); std::exit(3); }
    };
    const char* protocol=std::getenv("ATTENTION_SIM_CACHE_PROTOCOL");
    const bool single=protocol!=nullptr;
    const bool cold=single && std::string(protocol)=="evicted";
    const int count=single?1:options.iterations;
    unsigned *evict=nullptr,*checksum=nullptr;
    int cache_bytes=0;
    if(cold){
      check(cudaDeviceGetAttribute(&cache_bytes,cudaDevAttrL2CacheSize,0));
      check(cudaMalloc(&evict,2*cache_bytes));
      check(cudaMemset(evict,1,2*cache_bytes));
      check(cudaMalloc(&checksum,256*256*sizeof(unsigned)));
    }
    check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
    // Record the isolated core on device so an idle host enqueue gap
    // cannot appear on only one side of the hot/cold comparison.
    if(single) check(cudaEventRecordWithFlags(events[0], stream, cudaEventRecordExternal));
    for (int i = 0; i < count; ++i)
      if (op.run(stream) != cutlass::Status::kSuccess) std::exit(4);
    if(single) check(cudaEventRecordWithFlags(events[1], stream, cudaEventRecordExternal));
    check(cudaStreamEndCapture(stream, &graph));
    check(cudaGraphInstantiate(&exec, graph, 0));
    for (int i = 0; i < 5; ++i) check(cudaGraphLaunch(exec, stream));
    check(cudaStreamSynchronize(stream));
    std::vector<float> samples;
    std::cout << "samples_us";
    for (int i = 0; i < 7; ++i) {
      if(cold) condition_l2<<<256,256,0,stream>>>(evict,checksum,2*cache_bytes/sizeof(unsigned));
      if(!single) check(cudaEventRecord(events[0], stream));
      check(cudaGraphLaunch(exec, stream));
      if(!single) check(cudaEventRecord(events[1], stream));
      check(cudaEventSynchronize(events[1]));
      float ms = 0;
      check(cudaEventElapsedTime(&ms, events[0], events[1]));
      samples.push_back(ms / count);
      std::cout << " " << samples.back() * 1000;
    }
    std::cout << std::endl;
    std::sort(samples.begin(), samples.end());
    float runtime_ms = samples[3];
    check(cudaGraphExecDestroy(exec));
    check(cudaGraphDestroy(graph));
    check(cudaStreamDestroy(stream));
    if(cold){check(cudaFree(evict));check(cudaFree(checksum));}
    for (auto event : events) check(cudaEventDestroy(event));
