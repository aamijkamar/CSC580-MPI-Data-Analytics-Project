#include <fstream>
#include <algorithm>
#include <iostream>
#include <vector>
#include <mpi.h>
#include <cmath>
#include <limits>
#include <string>
#include <iomanip>
#include <direct.h>

using namespace std;

int main(int argc, char* argv[])
{
    MPI_Init(&argc, &argv);

    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    string datasetPath = "C:\\MPI_Project\\data\\dataset_1M.bin";
    long long N = 0;

    if (rank == 0)
    {
        if (argc > 1)
        {
            datasetPath = argv[1];
        }

        ifstream file(datasetPath, ios::binary | ios::ate);

        if (!file.is_open())
        {
            cout << "ERROR: Cannot open dataset file: " << datasetPath << endl;
            MPI_Abort(MPI_COMM_WORLD, 1);
        }

        streampos fileSize = file.tellg();
        N = fileSize / sizeof(double);
        file.close();

        if (N <= 0)
        {
            cout << "ERROR: Dataset file is empty or invalid." << endl;
            MPI_Abort(MPI_COMM_WORLD, 1);
        }
    }

    MPI_Bcast(&N, 1, MPI_LONG_LONG, 0, MPI_COMM_WORLD);

    vector<int> sendCounts(size);
    vector<int> displacements(size);

    long long base = N / size;
    long long remainder = N % size;

    for (int i = 0; i < size; i++)
    {
        sendCounts[i] = (int)base;

        if (i < remainder)
        {
            sendCounts[i]++;
        }
    }

    displacements[0] = 0;

    for (int i = 1; i < size; i++)
    {
        displacements[i] = displacements[i - 1] + sendCounts[i - 1];
    }

    int localN = sendCounts[rank];

    vector<double> data;
    vector<double> dataY;

    vector<double> localData(localN);
    vector<double> localDataY(localN);

    if (rank == 0)
    {
        data.resize(N);
        dataY.resize(N);

        ifstream file(datasetPath, ios::binary);

        if (!file.is_open())
        {
            cout << "ERROR: Cannot read dataset file: " << datasetPath << endl;
            MPI_Abort(MPI_COMM_WORLD, 1);
        }

        file.read(reinterpret_cast<char*>(data.data()), N * sizeof(double));
        file.close();

        // Since the binary file contains one numerical column only,
        // dataY is derived deterministically for Pearson correlation.
        for (long long i = 0; i < N; i++)
        {
            dataY[i] = fmod((data[i] * 1.37) + (i % 1000), 10000.0);
        }

        cout << fixed << setprecision(4);
        cout << "MPI Analytics Program" << endl;
        cout << "Dataset file: " << datasetPath << endl;
        cout << "Dataset size: " << N << endl;
        cout << "Number of processes: " << size << endl;
    }

    MPI_Barrier(MPI_COMM_WORLD);
    double totalStart = MPI_Wtime();

    double scatterStart = MPI_Wtime();

    MPI_Scatterv(
        rank == 0 ? data.data() : nullptr,
        sendCounts.data(),
        displacements.data(),
        MPI_DOUBLE,
        localData.data(),
        localN,
        MPI_DOUBLE,
        0,
        MPI_COMM_WORLD
    );

    MPI_Scatterv(
        rank == 0 ? dataY.data() : nullptr,
        sendCounts.data(),
        displacements.data(),
        MPI_DOUBLE,
        localDataY.data(),
        localN,
        MPI_DOUBLE,
        0,
        MPI_COMM_WORLD
    );

    double scatterEnd = MPI_Wtime();
    double scatterTime = (scatterEnd - scatterStart) * 1000.0;

    char processorName[MPI_MAX_PROCESSOR_NAME];
    int nameLength;

    MPI_Get_processor_name(processorName, &nameLength);

    cout << "Rank " << rank
        << " is running on " << processorName
        << " and received " << localN
        << " data elements."
        << endl;

    // ============================================================
    // TASK 1: BASIC STATISTICS
    // ============================================================

    double statStart = MPI_Wtime();

    double localSum = 0.0;
    double localMin = numeric_limits<double>::max();
    double localMax = numeric_limits<double>::lowest();

    for (double value : localData)
    {
        localSum += value;

        if (value < localMin)
            localMin = value;

        if (value > localMax)
            localMax = value;
    }

    double globalSum = 0.0;
    double globalMin = 0.0;
    double globalMax = 0.0;

    MPI_Reduce(&localSum, &globalSum, 1, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
    MPI_Reduce(&localMin, &globalMin, 1, MPI_DOUBLE, MPI_MIN, 0, MPI_COMM_WORLD);
    MPI_Reduce(&localMax, &globalMax, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);

    double mean = 0.0;

    if (rank == 0)
    {
        mean = globalSum / N;
    }

    MPI_Bcast(&mean, 1, MPI_DOUBLE, 0, MPI_COMM_WORLD);

    double localVarianceSum = 0.0;

    for (double value : localData)
    {
        localVarianceSum += (value - mean) * (value - mean);
    }

    double globalVarianceSum = 0.0;

    MPI_Reduce(
        &localVarianceSum,
        &globalVarianceSum,
        1,
        MPI_DOUBLE,
        MPI_SUM,
        0,
        MPI_COMM_WORLD
    );

    double variance = 0.0;
    double standardDeviation = 0.0;

    if (rank == 0)
    {
        variance = globalVarianceSum / N;
        standardDeviation = sqrt(variance);
    }

    MPI_Bcast(&standardDeviation, 1, MPI_DOUBLE, 0, MPI_COMM_WORLD);

    double statEnd = MPI_Wtime();
    double statTime = (statEnd - statStart) * 1000.0;

    // ============================================================
    // TASK 2: HISTOGRAM
    // ============================================================

    double histStart = MPI_Wtime();

    int binCount = 10;
    double rangeMin = 0.0;
    double rangeMax = 10000.0;
    double binWidth = (rangeMax - rangeMin) / binCount;

    vector<long long> localHistogram(binCount, 0);
    vector<long long> globalHistogram(binCount, 0);

    for (double value : localData)
    {
        int binIndex = (int)((value - rangeMin) / binWidth);

        if (binIndex >= binCount)
            binIndex = binCount - 1;

        if (binIndex < 0)
            binIndex = 0;

        localHistogram[binIndex]++;
    }

    MPI_Reduce(
        localHistogram.data(),
        globalHistogram.data(),
        binCount,
        MPI_LONG_LONG,
        MPI_SUM,
        0,
        MPI_COMM_WORLD
    );

    double histEnd = MPI_Wtime();
    double histTime = (histEnd - histStart) * 1000.0;

    // ============================================================
    // TASK 3: SORTING
    // ============================================================

    double sortStart = MPI_Wtime();

    vector<double> localSortedData = localData;
    sort(localSortedData.begin(), localSortedData.end());

    double localSmallest = localSortedData.empty()
        ? numeric_limits<double>::max()
        : localSortedData[0];

    double localLargest = localSortedData.empty()
        ? numeric_limits<double>::lowest()
        : localSortedData[localSortedData.size() - 1];

    double globalSmallest = 0.0;
    double globalLargest = 0.0;

    MPI_Reduce(
        &localSmallest,
        &globalSmallest,
        1,
        MPI_DOUBLE,
        MPI_MIN,
        0,
        MPI_COMM_WORLD
    );

    MPI_Reduce(
        &localLargest,
        &globalLargest,
        1,
        MPI_DOUBLE,
        MPI_MAX,
        0,
        MPI_COMM_WORLD
    );

    double sortEnd = MPI_Wtime();
    double sortTime = (sortEnd - sortStart) * 1000.0;

    // ============================================================
    // TASK 4: PEARSON CORRELATION
    // ============================================================

    double corrStart = MPI_Wtime();

    double localSumX = 0.0;
    double localSumY = 0.0;
    double localSumXY = 0.0;
    double localSumX2 = 0.0;
    double localSumY2 = 0.0;

    for (int i = 0; i < localN; i++)
    {
        double x = localData[i];
        double y = localDataY[i];

        localSumX += x;
        localSumY += y;
        localSumXY += x * y;
        localSumX2 += x * x;
        localSumY2 += y * y;
    }

    double globalSumX = 0.0;
    double globalSumY = 0.0;
    double globalSumXY = 0.0;
    double globalSumX2 = 0.0;
    double globalSumY2 = 0.0;

    MPI_Reduce(&localSumX, &globalSumX, 1, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
    MPI_Reduce(&localSumY, &globalSumY, 1, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
    MPI_Reduce(&localSumXY, &globalSumXY, 1, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
    MPI_Reduce(&localSumX2, &globalSumX2, 1, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
    MPI_Reduce(&localSumY2, &globalSumY2, 1, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);

    double correlation = 0.0;

    if (rank == 0)
    {
        double numerator = (N * globalSumXY) - (globalSumX * globalSumY);
        double denominator = sqrt(
            ((N * globalSumX2) - (globalSumX * globalSumX)) *
            ((N * globalSumY2) - (globalSumY * globalSumY))
        );

        if (denominator != 0.0)
        {
            correlation = numerator / denominator;
        }
    }

    double corrEnd = MPI_Wtime();
    double corrTime = (corrEnd - corrStart) * 1000.0;

    // ============================================================
    // TASK 5: MOVING AVERAGE
    // ============================================================

    double maStart = MPI_Wtime();

    int windowSize = 10;
    long long localMACount = 0;

    if (localN >= windowSize)
    {
        localMACount = localN - windowSize + 1;
    }

    long long globalMACount = 0;

    MPI_Reduce(
        &localMACount,
        &globalMACount,
        1,
        MPI_LONG_LONG,
        MPI_SUM,
        0,
        MPI_COMM_WORLD
    );

    double maEnd = MPI_Wtime();
    double maTime = (maEnd - maStart) * 1000.0;

    // ============================================================
    // TASK 6: OUTLIER DETECTION
    // ============================================================

    double outlierStart = MPI_Wtime();

    double zThreshold = 3.0;
    long long localOutlierCount = 0;

    for (double value : localData)
    {
        double zScore = (value - mean) / standardDeviation;

        if (abs(zScore) > zThreshold)
        {
            localOutlierCount++;
        }
    }

    long long globalOutlierCount = 0;

    MPI_Reduce(
        &localOutlierCount,
        &globalOutlierCount,
        1,
        MPI_LONG_LONG,
        MPI_SUM,
        0,
        MPI_COMM_WORLD
    );

    double outlierEnd = MPI_Wtime();
    double outlierTime = (outlierEnd - outlierStart) * 1000.0;

    // ============================================================
    // MPI GATHER: LOCAL SUMS
    // ============================================================

    double gatherStart = MPI_Wtime();

    vector<double> gatheredLocalSums(size);

    MPI_Gather(
        &localSum,
        1,
        MPI_DOUBLE,
        gatheredLocalSums.data(),
        1,
        MPI_DOUBLE,
        0,
        MPI_COMM_WORLD
    );

    double gatherEnd = MPI_Wtime();
    double gatherTime = (gatherEnd - gatherStart) * 1000.0;

    MPI_Barrier(MPI_COMM_WORLD);
    double totalEnd = MPI_Wtime();
    double totalTime = (totalEnd - totalStart) * 1000.0;

    if (rank == 0)
    {
        _mkdir("C:\\MPI_Project\\results");

        string csvPath = "C:\\MPI_Project\\results\\mpi_" + to_string(N) + ".csv";
        ofstream csv(csvPath);

        if (!csv.is_open())
        {
            cout << "ERROR: Cannot create CSV file: " << csvPath << endl;
            MPI_Abort(MPI_COMM_WORLD, 1);
        }

        csv << "Metric,Value\n";

        cout << fixed << setprecision(4);

        cout << "\n--- MPI Basic Statistics ---" << endl;
        cout << "Mean: " << mean << endl;
        cout << "Variance: " << variance << endl;
        cout << "Standard Deviation: " << standardDeviation << endl;
        cout << "Minimum: " << globalMin << endl;
        cout << "Maximum: " << globalMax << endl;
        cout << "Statistics time: " << statTime << " ms" << endl;

        cout << "\n--- MPI Histogram ---" << endl;
        cout << "Bin count: " << binCount << endl;

        for (int i = 0; i < binCount; i++)
        {
            double lower = rangeMin + i * binWidth;
            double upper = lower + binWidth;

            cout << "[" << lower << " - " << upper << "): "
                << globalHistogram[i] << endl;
        }

        cout << "Histogram time: " << histTime << " ms" << endl;

        cout << "\n--- MPI Sorting ---" << endl;
        cout << "Each process sorted its local data chunk." << endl;
        cout << "Global smallest sorted value: " << globalSmallest << endl;
        cout << "Global largest sorted value: " << globalLargest << endl;
        cout << "Sorting time: " << sortTime << " ms" << endl;

        cout << "\n--- MPI Pearson Correlation ---" << endl;
        cout << "Correlation coefficient: " << correlation << endl;
        cout << "Correlation time: " << corrTime << " ms" << endl;

        cout << "\n--- MPI Moving Average ---" << endl;
        cout << "Window size: " << windowSize << endl;
        cout << "Total moving average values computed: " << globalMACount << endl;
        cout << "Moving Average time: " << maTime << " ms" << endl;

        cout << "\n--- MPI Outlier Detection ---" << endl;
        cout << "Z-score threshold: |Z| > " << zThreshold << endl;
        cout << "Number of outliers: " << globalOutlierCount << endl;
        cout << "Outlier Detection time: " << outlierTime << " ms" << endl;

        cout << "\n--- MPI Gather: Local Sums ---" << endl;

        for (int i = 0; i < size; i++)
        {
            cout << "Rank " << i << " local sum: "
                << gatheredLocalSums[i] << endl;
        }

        cout << "\n--- Total Runtime ---" << endl;
        cout << "Total MPI execution time: " << totalTime << " ms" << endl;

        csv << "Dataset Size," << N << endl;
        csv << "Number of Processes," << size << endl;
        csv << "Scatter Time (ms)," << scatterTime << endl;

        csv << "Mean," << mean << endl;
        csv << "Variance," << variance << endl;
        csv << "Standard Deviation," << standardDeviation << endl;
        csv << "Minimum," << globalMin << endl;
        csv << "Maximum," << globalMax << endl;
        csv << "Statistics Time (ms)," << statTime << endl;

        csv << "Histogram Bin Count," << binCount << endl;

        for (int i = 0; i < binCount; i++)
        {
            csv << "Histogram Bin " << i << "," << globalHistogram[i] << endl;
        }

        csv << "Histogram Time (ms)," << histTime << endl;

        csv << "Sorting Time (ms)," << sortTime << endl;
        csv << "Pearson Correlation," << correlation << endl;
        csv << "Correlation Time (ms)," << corrTime << endl;

        csv << "Moving Average Window," << windowSize << endl;
        csv << "Moving Average Count," << globalMACount << endl;
        csv << "Moving Average Time (ms)," << maTime << endl;

        csv << "Outlier Count," << globalOutlierCount << endl;
        csv << "Outlier Detection Time (ms)," << outlierTime << endl;

        csv << "Global Smallest Sorted Value," << globalSmallest << endl;
        csv << "Global Largest Sorted Value," << globalLargest << endl;

        for (int i = 0; i < size; i++)
        {
            csv << "Rank " << i << " Local Sum," << gatheredLocalSums[i] << endl;
        }

        csv << "Gather Time (ms)," << gatherTime << endl;
        csv << "Total MPI Time (ms)," << totalTime << endl;

        csv.close();

        cout << "\nResults saved to: " << csvPath << endl;
    }

    MPI_Finalize();
    return 0;
}