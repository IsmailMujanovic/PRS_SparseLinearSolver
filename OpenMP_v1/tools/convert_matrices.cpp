#include "../include/matrix.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

struct CoordinateEntry {
    std::size_t row;
    std::size_t column;
    Complex value;
};

Matrix readCoordinateMatrix(const std::string& inputPath) {
    std::ifstream input(inputPath);
    if (!input) {
        throw std::runtime_error("cannot open input file: " + inputPath);
    }

    std::vector<CoordinateEntry> entries;
    std::size_t maxRow = 0;
    std::size_t maxColumn = 0;
    std::string line;
    std::size_t lineNumber = 0;

    while (std::getline(input, line)) {
        lineNumber++;
        const auto firstCharacter = line.find_first_not_of(" \t\r");
        if (firstCharacter == std::string::npos || line[firstCharacter] == '#') {
            continue;
        }

        std::istringstream record(line);
        long long oneBasedRow;
        long long oneBasedColumn;
        double real;
        double imaginary;
        std::string extra;
        if (!(record >> oneBasedRow >> oneBasedColumn >> real >> imaginary) || (record >> extra)) {
            throw std::runtime_error(inputPath + ":" + std::to_string(lineNumber) +
                                     ": expected exactly four fields");
        }
        if (oneBasedRow <= 0 || oneBasedColumn <= 0) {
            throw std::runtime_error(inputPath + ":" + std::to_string(lineNumber) +
                                     ": row and column indices must be positive");
        }
        if (!std::isfinite(real) || !std::isfinite(imaginary)) {
            throw std::runtime_error(inputPath + ":" + std::to_string(lineNumber) +
                                     ": matrix value must be finite");
        }

        auto row = static_cast<std::size_t>(oneBasedRow - 1);
        auto column = static_cast<std::size_t>(oneBasedColumn - 1);
        maxRow = std::max(maxRow, row + 1);
        maxColumn = std::max(maxColumn, column + 1);
        entries.push_back({row, column, Complex(real, imaginary)});
    }
    if (input.bad()) {
        throw std::runtime_error("failed while reading input file: " + inputPath);
    }
    if (entries.empty()) {
        throw std::runtime_error("input file contains no matrix entries: " + inputPath);
    }
    if (maxRow != maxColumn) {
        throw std::runtime_error("matrix coordinates do not describe a square matrix: " + inputPath);
    }

    std::sort(entries.begin(), entries.end(), [](const CoordinateEntry& left, const CoordinateEntry& right) {
        if (left.column != right.column) {
            return left.column < right.column;
        }
        return left.row < right.row;
    });

    Matrix matrix(maxRow);
    std::size_t entryIndex = 0;
    for (std::size_t column = 0; column < matrix.n; column++) {
        while (entryIndex < entries.size() && entries[entryIndex].column == column) {
            const auto row = entries[entryIndex].row;
            Complex value(0.0, 0.0);
            while (entryIndex < entries.size() && entries[entryIndex].column == column &&
                   entries[entryIndex].row == row) {
                value += entries[entryIndex].value;
                entryIndex++;
            }
            if (!std::isfinite(value.real()) || !std::isfinite(value.imag())) {
                throw std::runtime_error("summed duplicate entries produced a non-finite value");
            }
            if (value != Complex(0.0, 0.0)) {
                matrix.row_indices.push_back(row);
                matrix.values.push_back(value);
            }
        }
        matrix.col_ptr[column + 1] = matrix.values.size();
    }

    return matrix;
}

void writeCscMatrix(const Matrix& matrix, const std::string& outputPath) {
    std::ofstream output(outputPath);
    if (!output) {
        throw std::runtime_error("cannot open output file: " + outputPath);
    }

    output << "# CSC matrix; indices and column pointers are zero-based\n";
    output << matrix.n << ' ' << matrix.values.size() << '\n';
    output << "# col_ptr (n+1 entries)\n";
    for (const auto pointer : matrix.col_ptr) {
        output << pointer << '\n';
    }
    output << "# row_index real_part imaginary_part (column-major)\n";
    output << std::setprecision(std::numeric_limits<double>::max_digits10);
    for (std::size_t index = 0; index < matrix.values.size(); index++) {
        output << matrix.row_indices[index] << ' '
               << matrix.values[index].real() << ' '
               << matrix.values[index].imag() << '\n';
    }
    if (!output) {
        throw std::runtime_error("failed while writing output file: " + outputPath);
    }
}

bool validIdentifier(const std::string& identifier) {
    if (identifier.empty() ||
        !(std::isalpha(static_cast<unsigned char>(identifier[0])) || identifier[0] == '_')) {
        return false;
    }
    return std::all_of(identifier.begin() + 1, identifier.end(), [](unsigned char character) {
        return std::isalnum(character) || character == '_';
    });
}

void writeCppMatrix(const Matrix& matrix, const std::string& outputPath, const std::string& variableName) {
    if (!validIdentifier(variableName)) {
        throw std::runtime_error("invalid C++ variable name: " + variableName);
    }

    std::ofstream output(outputPath);
    if (!output) {
        throw std::runtime_error("cannot open output file: " + outputPath);
    }

    output << "#include \"../include/pegase_matrices.hpp\"\n\n";
    output << "const Matrix " << variableName << " = [] {\n";
    output << "    Matrix matrix(" << matrix.n << ");\n";
    output << "    matrix.col_ptr = {\n";
    for (std::size_t index = 0; index < matrix.col_ptr.size(); index++) {
        if (index % 12 == 0) {
            output << "        ";
        }
        output << matrix.col_ptr[index];
        if (index + 1 != matrix.col_ptr.size()) {
            output << ", ";
        }
        if (index % 12 == 11 || index + 1 == matrix.col_ptr.size()) {
            output << '\n';
        }
    }
    output << "    };\n    matrix.row_indices = {\n";
    for (std::size_t index = 0; index < matrix.row_indices.size(); index++) {
        if (index % 16 == 0) {
            output << "        ";
        }
        output << matrix.row_indices[index];
        if (index + 1 != matrix.row_indices.size()) {
            output << ", ";
        }
        if (index % 16 == 15 || index + 1 == matrix.row_indices.size()) {
            output << '\n';
        }
    }
    output << "    };\n    matrix.values = {\n";
    output << std::setprecision(std::numeric_limits<double>::max_digits10);
    for (std::size_t index = 0; index < matrix.values.size(); index++) {
        if (index % 2 == 0) {
            output << "        ";
        }
        output << "Complex{" << matrix.values[index].real() << ", "
               << matrix.values[index].imag() << "}";
        if (index + 1 != matrix.values.size()) {
            output << ", ";
        }
        if (index % 2 == 1 || index + 1 == matrix.values.size()) {
            output << '\n';
        }
    }
    output << "    };\n    return matrix;\n}();\n";
    if (!output) {
        throw std::runtime_error("failed while writing output file: " + outputPath);
    }
}

void convertCoordinateMatrixToCsc(const std::string& inputPath, const std::string& outputPath) {
    auto matrix = readCoordinateMatrix(inputPath);
    writeCscMatrix(matrix, outputPath);
    std::cout << inputPath << " -> " << outputPath
              << " (n=" << matrix.n << ", nnz=" << matrix.values.size() << ")\n";
}

void convertCoordinateMatrixToCpp(const std::string& inputPath, const std::string& outputPath,
                                  const std::string& variableName) {
    auto matrix = readCoordinateMatrix(inputPath);
    writeCppMatrix(matrix, outputPath, variableName);
    std::cout << inputPath << " -> " << outputPath << " (" << variableName
              << ", n=" << matrix.n << ", nnz=" << matrix.values.size() << ")\n";
}

}

int main(int argc, char* argv[]) {
    try {
        if (argc == 3) {
            convertCoordinateMatrixToCsc(argv[1], argv[2]);
        } else if (argc == 5 && std::string(argv[1]) == "--cpp") {
            convertCoordinateMatrixToCpp(argv[2], argv[3], argv[4]);
        } else {
            std::cerr << "Usage:\n"
                      << "  convert_matrices <input-coordinate-file> <output-csc-file>\n"
                      << "  convert_matrices --cpp <input-coordinate-file> <output-cpp-file> <matrix-variable>\n";
            return 2;
        }
    } catch (const std::exception& error) {
        std::cerr << "Conversion failed: " << error.what() << '\n';
        return 1;
    }
    return 0;
}
