#include <fstream>
#include <algorithm>
#include <iostream>
#include <vector>
#include <random>
#include <mpi.h>
#include <cmath>
#include <limits>

using namespace std;

int main(int argc, char* argv[])
{
    MPI_Init(&argc, &argv);

    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    string datasetPath = "C:\\MPI_Project\\data\\dataset_1M.bin";
    long long N = 0;

    if (rank == 0 && argc > 1)
    {
        datasetPath = argv[1];

        ifstream file(datasetPath, ios::binary | ios::ate);
        N = file.tellg() / sizeof(double);
        file.close();
    }

    MPI_Bcast(&N, 1, MPI_LONG_LONG, 0, MPI_COMM_WORLD);

    MPI_Bcast(&N, 1, MPI_LONG_LONG, 0, MPI_COMM_WORLD);

    long long localN = N / size;
    long long adjustedN = localN * size;

    vector<double> data;
    vector<double> dataY;

    vector<double> localData(localN);
    vector<double> localDataY(localN);

    if (rank == 0)
    {
        data.resize(adjustedN);
        dataY.resize(adjustedN);

        ifstream file(datasetPath, ios::binary);
        file.read(reinterpret_cast<char*>(data.data()), adjustedN * sizeof(double));
        file.close();

        dataY = data;

        cout << "MPI Analytics Program" << endl;
        cout << "Dataset size: " << adjustedN << endl;
        cout << "Number of processes: " << size << endl;
    }

    MPI_Barrier(MPI_COMM_WORLD);
    double start = MPI_Wtime();

    MPI_Scatter(
        data.data(),
        (int)localN,
        MPI_DOUBLE,
        localData.data(),
        (int)localN,
        MPI_DOUBLE,
        0,
        MPI_COMM_WORLD
    );

    MPI_Scatter(
        dataY.data(),
        (int)localN,
        MPI_DOUBLE,
        localDataY.data(),
        (int)localN,
        MPI_DOUBLE,
        0,
        MPI_COMM_WORLD
    );

    char processorName[MPI_MAX_PROCESSOR_NAME];
    int nameLength;

    MPI_Get_processor_name(processorName, &nameLength);

    cout << "Rank " << rank
        << " is running on " << processorName
        << " and received " << localN
        << " data elements."
        << endl;

    double localSum = 0.0;
    double localMin = numeric_limits<double>::max();
    double localMax = numeric_limits<double>::lowest();

    for (double value : localData)
    {
        localSum += value;
        if (value < localMin) localMin = value;
        if (value > localMax) localMax = value;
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
        mean = globalSum / adjustedN;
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

    // ---------- MPI Histogram ----------
    int binCount = 10;
    double rangeMin = 0.0;
    double rangeMax = 10000.0;
    double binWidth = (rangeMax - rangeMin) / binCount;

    vector<int> localHistogram(binCount, 0);
    vector<int> globalHistogram(binCount, 0);

    for (double value : localData)
    {
        int binIndex = (int)((value - rangeMin) / binWidth);

        if (binIndex >= binCount)
            binIndex = binCount - 1;

        localHistogram[binIndex]++;
    }

    MPI_Reduce(
        localHistogram.data(),
        globalHistogram.data(),
        binCount,
        MPI_INT,
        MPI_SUM,
        0,
        MPI_COMM_WORLD
    );

    // ---------- MPI Pearson Correlation ----------
    double localSumX = 0.0;
    double localSumY = 0.0;
    double localSumXY = 0.0;
    double localSumX2 = 0.0;
    double localSumY2 = 0.0;

    for (long long i = 0; i < localN; i++)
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

    // ---------- MPI Moving Average ----------
    int windowSize = 10;
    vector<double> localMovingAverage;

    for (long long i = 0; i <= localN - windowSize; i++)
    {
        double windowSum = 0.0;

        for (int j = 0; j < windowSize; j++)
        {
            windowSum += localData[i + j];
        }

        localMovingAverage.push_back(windowSum / windowSize);
    }

    int localMACount = (int)localMovingAverage.size();
    int globalMACount = 0;

    MPI_Reduce(
        &localMACount,
        &globalMACount,
        1,
        MPI_INT,
        MPI_SUM,
        0,
        MPI_COMM_WORLD
    );

    // ---------- MPI Outlier Detection ----------
    double variance = 0.0;
    double standardDeviation = 0.0;

    if (rank == 0)
    {
        variance = globalVarianceSum / adjustedN;
        standardDeviation = sqrt(variance);
    }

    MPI_Bcast(&standardDeviation, 1, MPI_DOUBLE, 0, MPI_COMM_WORLD);
    double zThreshold = 3.0;
    int localOutlierCount = 0;

    for (double value : localData)
    {
        double zScore = (value - mean) / standardDeviation;

        if (abs(zScore) > zThreshold)
        {
            localOutlierCount++;
        }
    }

    int globalOutlierCount = 0;

    MPI_Reduce(
        &localOutlierCount,
        &globalOutlierCount,
        1,
        MPI_INT,
        MPI_SUM,
        0,
        MPI_COMM_WORLD
    );

    // ---------- MPI Sorting ----------
    vector<double> localSortedData = localData;

    sort(localSortedData.begin(), localSortedData.end());

    double localSmallest = localSortedData[0];
    double localLargest = localSortedData[localSortedData.size() - 1];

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

    double end = MPI_Wtime();

    if (rank == 0)
    {
        ofstream csv("mpi_results.csv");
        csv << "Metric,Value\n";
        cout << "\n--- MPI Basic Statistics ---" << endl;
        cout << "Mean: " << mean << endl;
        cout << "Variance: " << variance << endl;
        cout << "Standard Deviation: " << standardDeviation << endl;
        cout << "Minimum: " << globalMin << endl;
        cout << "Maximum: " << globalMax << endl;
        cout << "Statistics time: " << (end - start) * 1000 << " ms" << endl;
        cout << "\n--- MPI Histogram ---" << endl;
        cout << "Bin count: " << binCount << endl;

        for (int i = 0; i < binCount; i++)
        {
            double lower = rangeMin + i * binWidth;
            double upper = lower + binWidth;

            cout << "[" << lower << " - " << upper << "): "
                << globalHistogram[i] << endl;
        }

        double numerator = (adjustedN * globalSumXY) - (globalSumX * globalSumY);
        double denominator = sqrt(
            ((adjustedN * globalSumX2) - (globalSumX * globalSumX)) *
            ((adjustedN * globalSumY2) - (globalSumY * globalSumY))
        );

        double correlation = numerator / denominator;

        cout << "\n--- MPI Pearson Correlation ---" << endl;
        cout << "Correlation coefficient: " << correlation << endl;
        cout << "\n--- MPI Moving Average ---" << endl;
        cout << "Window size: " << windowSize << endl;
        cout << "Total moving average values computed: " << globalMACount << endl;
        cout << "\n--- MPI Outlier Detection ---" << endl;
        cout << "Z-score threshold: |Z| > " << zThreshold << endl;
        cout << "Number of outliers: " << globalOutlierCount << endl;
        cout << "\n--- MPI Sorting ---" << endl;
        cout << "Each process sorted its local data chunk." << endl;
        cout << "Global smallest sorted value: " << globalSmallest << endl;
        cout << "Global largest sorted value: " << globalLargest << endl;
        cout << "\n--- MPI Gather: Local Sums ---" << endl;

        for (int i = 0; i < size; i++)
        {
            cout << "Rank " << i << " local sum: "
                << gatheredLocalSums[i] << endl;
        }

        csv << "Dataset Size," << adjustedN << endl;
        csv << "Number of Processes," << size << endl;
        csv << "Mean," << mean << endl;
        csv << "Variance," << variance << endl;
        csv << "Standard Deviation," << standardDeviation << endl;
        csv << "Minimum," << globalMin << endl;
        csv << "Maximum," << globalMax << endl;
        csv << "Pearson Correlation," << correlation << endl;
        csv << "Moving Average Window," << windowSize << endl;
        csv << "Moving Average Count," << globalMACount << endl;
        csv << "Outlier Count," << globalOutlierCount << endl;
        csv << "Global Smallest Sorted Value," << globalSmallest << endl;
        csv << "Global Largest Sorted Value," << globalLargest << endl;
        csv << "Total MPI Time (ms)," << (end - start) * 1000 << endl;

        csv.close();

        cout << "\nResults saved to mpi_results.csv" << endl;
    }

    MPI_Finalize();
    return 0;
}