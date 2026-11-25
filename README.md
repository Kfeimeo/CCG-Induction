# README #

This is the README file for the CCG Induction, models, CCGbank Simplification, etc in 

*Induction*

    Y. Bisk and J. Hockenmaier, “Simple Robust Grammar Induction with Combinatory Categorial Grammars,” 
    in Proceedings of the Twenty-Sixth Conference on Artificial Intelligence (AAAI-12), Toronto, Canada, 
    July 2012, pp. 1643–1649

*Model*

    Y. Bisk and J. Hockenmaier, “An HDP Model for Inducing Combinatory Categorial Grammars,” 
    Transactions of the Association for Computational Linguistics, pp. 75–88, 2013.

*CCGbank Simplification/Evaluation*

    Y. Bisk and J. Hockenmaier, “Probing the linguistic strengths and limitations of unsupervised 
    grammar induction,” in Proceedings of the 53rd Annual Meeting of the Association for Computational 
    Linguistics (Volume 1: Long Papers), Beijing,China, July 2015


Please don't hesitate to contact me or file bugs.  I have tried to clean up the code, but may have introduced bugs or deleted something important in the process.  Thanks!

### Checkout the code ###
```
git clone https://github.com/ybisk/CCG-Induction.git
```

### Compiling Maven code ###
* [Download and Install Maven](http://maven.apache.org/download.cgi)
* Move into git repo:  ```cd CCG-Induction/ ```
* Building a jar file: ```mvn package -DskipTests```

All the classes (and files under resources) are in ```target/```

### Running the code ###
```java -jar target/CCGInduction-1.0-jar-with-dependencies.jar```

    For training a parser/HMM: java -jar CCGInduction.jar config.txt
    For Evaluation:
	    java -cp CCGInduction.jar CCGInduction.evaluation.PARGDependencies
	    java -cp CCGInduction.jar CCGInduction.evaluation.CoNLLDependencies
	    java -cp CCGInduction.jar CCGInduction.evaluation.SupertagAccuracy
	    java -cp CCGInduction.jar CCGInduction.evaluation.TagEvaluator
    For Utilities:
	    java -cp CCGInduction.jar CCGInduction.utils.JSONFormat
	    java -cp CCGInduction.jar CCGInduction.utils.ConvertFromAUTO
	    java -cp CCGInduction.jar CCGInduction.utils.ComputeLexicon

> **Note for JDK 11+ / JDK 17–25**: `fst:2.16` chart serialization uses reflective access to JDK internals. The packaged `target/CCGInduction-1.0-jar-with-dependencies.jar` already embeds the required `Add-Opens` entry in `META-INF/MANIFEST.MF`, so `java -jar ...` works directly on JDK 8 through JDK 25 without extra flags. When running via `java -cp` or `mvn test` on JDK 11+, pass `--add-opens` flags for `java.base` (`java.lang`, `java.lang.reflect`, `java.util`, `java.util.concurrent`, `java.util.concurrent.atomic`, `java.math`, `java.io`, `java.net`, `java.nio`, `java.text`) and `java.desktop` (`java.awt`, `java.awt.geom`) to `ALL-UNNAMED`.

### Inside-Outside Backends (`ioBackend=cpu|cuda`) ###

By default (`ioBackend=cpu`), Inside-Outside runs on the multi-threaded CPU backend and does not require a CUDA toolkit, GPU, or native library.

#### Optional CUDA Native Build
To enable `ioBackend=cuda`, build the native JNI + CUDA library (`ccg_cuda_io`) after ensuring a CUDA Toolkit (`nvcc`), C++ compiler (MSVC on Windows / GCC on Linux), and JDK (`include/jni.h`) are available:

- **Windows (PowerShell)**:
  ```powershell
  powershell -ExecutionPolicy Bypass -File scripts/build_cuda_native.ps1
  ```
  Outputs `target/native/ccg_cuda_io.dll`. (Optional arguments: `-JdkHome`, `-CudaArch`, `-VcvarsPath`.)

- **Linux (Bash)**:
  ```bash
  bash scripts/build_cuda_native.sh
  ```
  Outputs `target/native/libccg_cuda_io.so`. (Optional env: `CUDA_ARCH=86`, `JAVA_HOME=...`.)

- **CMake (cross-platform)**:
  ```bash
  cmake -S src/main/native -B target/native-build
  cmake --build target/native-build --config Release
  ```

#### Running TinyStories (CPU vs CUDA)
- **CPU (default)**:
  ```bash
  java -jar target/CCGInduction-1.0-jar-with-dependencies.jar config/Config.TinyStories.properties ioBackend=cpu
  ```
- **CUDA**:
  ```powershell
  java "-Djava.library.path=target/native" -jar target/CCGInduction-1.0-jar-with-dependencies.jar config/Config.TinyStories.properties ioBackend=cuda
  ```
  *(Note: In Windows PowerShell, `-D...` arguments containing dots must be quoted, e.g. `"-Djava.library.path=target/native"`. When running from the repository root, `target/native/` is also searched automatically, so `java -jar target/CCGInduction-1.0-jar-with-dependencies.jar config/Config.TinyStories.properties ioBackend=cuda` works directly.)*

#### Large training corpora

```powershell
java -jar target/CCGInduction-1.0-jar-with-dependencies.jar config/Config.TinyStories.properties ioBackend=cuda chartSpillToDisk=true cudaBatchSentences=16 threadCount=4 folder=out/ExperimentOutput_TinyStories_LowMemory
```

- `chartSpillToDisk=true` writes compressed training charts to a temporary file. It works with CPU and CUDA. Use `-Djava.io.tmpdir=...` before `-jar` to select a drive with enough free space.
- CUDA reads and encodes one batch at a time in this mode. Smaller `cudaBatchSentences` values reduce peak batch memory. Every EM iteration still processes the full set of parsed charts before updating the model.
- If parsing itself runs out of memory, lower `threadCount` to reduce concurrent forests. Lowering `longestSentence` also reduces forest size and excludes longer sentences from training. The raw training sentences, grammar, and model still occupy JVM heap.

#### Supported Scope & Error Behavior
- **Supported models**: `HDPArgumentModel` (Bisk & Hockenmaier, 2013) and `ArgumentModel`.
- **Supported training mode**: `trainK=1`, `viterbi=false` (matches `config/Config.TinyStories.properties`).
- **Explicit errors (no silent CPU fallback)**: Selecting `ioBackend=cuda` throws a descriptive exception if the native library (`ccg_cuda_io`) cannot be loaded, no CUDA-capable GPU is available, `trainK != 1`, `viterbi=true`, or an unsupported model type is used.
- **Testing**:
  ```bash
  mvn test -DargLine="-Djava.library.path=target/native ..."
  ```
  Pure-Java tests and error-handling checks always run; GPU equivalence tests run when `ccg_cuda_io` and a CUDA device are available.

### FAQ ###
[Wiki](https://github.com/ybisk/CCG-Induction/wiki)
