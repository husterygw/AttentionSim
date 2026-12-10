  if (argc == 2 && std::string(args[1]) == "--batch") {
    std::string line;
    while (std::getline(std::cin, line)) {
      std::istringstream input(line);
      std::vector<std::string> fields{"attention-bench"};
      std::string word;
      while (input >> word) fields.push_back(word);
      std::vector<const char*> argv;
      for (auto& field : fields) argv.push_back(field.c_str());
      std::cout << "BEGIN_CASE" << std::endl;
      if (main_single(argv.size(), argv.data())) return 2;
      std::cout << "END_CASE" << std::endl;
    }
    return 0;
  }
