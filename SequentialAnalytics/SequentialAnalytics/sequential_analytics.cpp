#include <fstream>
#include <algorithm>
#include <cmath>
#include <limits>
#include <iostream>
#include <vector>
#include <random>
#include <chrono>
#include <iomanip>
#include <string>

using namespace std;

int main(int argc, char* argv[])
{
    auto total_start = chrono::high_resolution_clock::now();

    long long N = 1000000; 

    if (argc > 1)
    {
        N = atoll(argv[1]);
    }

    if (N <= 0)
    {
        cout << "ERROR: Invalid dataset size." << endl;
        cout << "Use example: SequentialAnalytics.exe 1000000" << endl;
        return 1;
    }

    string csvPath = "C:\\MPI_Project\\results\\sequential_" + to_string(N) + ".csv";
    ofstream csv(csvPath);

    if (!csv.is_open())
    {
        cout << "ERROR: Cannot create CSV file: " << csvPath << endl;
        cout << "Make sure C:\\MPI_Project\\results exists." << endl;
        return 1;
    }

    csv << "Metric,Value\n";

    cout << fixed << setprecision(4);

    cout << "Sequential Analytics Program" << endl;
    cout << "Dataset size: " << N << endl;

    csv << "Dataset Size," << N << endl;

    // ============================================================
    // DATA GENERATION
    // ============================================================

    auto gen_start = chrono::high_resolution_clock::now();

    vector<double> data;
    vector<double> dataY;

    data.reserve(N);
    dataY.reserve(N);

    mt19937_64 rng(42);
    uniform_real_distribution<double> dist(0.0, 10000.0);

    for (long long i = 0; i < N; i++)
    {
        double x = dist(rng);
        double y = dist(rng);

        data.push_back(x);
        dataY.push_back(y);
    }

    auto gen_end = chrono::high_resolution_clock::now();
    double gen_time = chrono::duration<double, milli>(gen_end - gen_start).count();

    cout << "Data generation time: " << gen_time << " ms" << endl;
    csv << "Data Generation Time (ms)," << gen_time << endl;

    // ============================================================
    // TASK 1: BASIC STATISTICS
    // ============================================================

    auto stat_start = chrono::high_resolution_clock::now();

    double sum = 0.0;
    double minValue = numeric_limits<double>::max();
    double maxValue = numeric_limits<double>::lowest();

    for (double value : data)
    {
        sum += value;

        if (value < minValue)
            minValue = value;

        if (value > maxValue)
            maxValue = value;
    }

    double mean = sum / N;

    double varianceSum = 0.0;

    for (double value : data)
    {
        varianceSum += (value - mean) * (value - mean);
    }

    double variance = varianceSum / N;
    double standardDeviation = sqrt(variance);

    auto stat_end = chrono::high_resolution_clock::now();
    double stat_time = chrono::duration<double, milli>(stat_end - stat_start).count();

    cout << "\n--- Basic Statistics ---" << endl;
    cout << "Mean: " << mean << endl;
    cout << "Variance: " << variance << endl;
    cout << "Standard Deviation: " << standardDeviation << endl;
    cout << "Minimum: " << minValue << endl;
    cout << "Maximum: " << maxValue << endl;
    cout << "Statistics time: " << stat_time << " ms" << endl;

    csv << "Mean," << mean << endl;
    csv << "Variance," << variance << endl;
    csv << "Standard Deviation," << standardDeviation << endl;
    csv << "Minimum," << minValue << endl;
    csv << "Maximum," << maxValue << endl;
    csv << "Statistics Time (ms)," << stat_time << endl;

    // ============================================================
    // TASK 2: HISTOGRAM
    // ============================================================

    auto hist_start = chrono::high_resolution_clock::now();

    int binCount = 10;
    vector<long long> histogram(binCount, 0);

    double rangeMin = 0.0;
    double rangeMax = 10000.0;
    double binWidth = (rangeMax - rangeMin) / binCount;

    for (double value : data)
    {
        int binIndex = (int)((value - rangeMin) / binWidth);

        if (binIndex >= binCount)
            binIndex = binCount - 1;

        histogram[binIndex]++;
    }

    auto hist_end = chrono::high_resolution_clock::now();
    double hist_time = chrono::duration<double, milli>(hist_end - hist_start).count();

    cout << "\n--- Histogram ---" << endl;
    cout << "Bin count: " << binCount << endl;

    csv << "Histogram Bin Count," << binCount << endl;

    for (int i = 0; i < binCount; i++)
    {
        double lower = rangeMin + i * binWidth;
        double upper = lower + binWidth;

        cout << "[" << lower << " - " << upper << "): "
            << histogram[i] << endl;

        csv << "Histogram Bin " << i << "," << histogram[i] << endl;
    }

    cout << "Histogram time: " << hist_time << " ms" << endl;
    csv << "Histogram Time (ms)," << hist_time << endl;

    // ============================================================
    // TASK 3: SORTING
    // ============================================================

    auto sort_start = chrono::high_resolution_clock::now();

    vector<double> sortedData = data;
    sort(sortedData.begin(), sortedData.end());

    auto sort_end = chrono::high_resolution_clock::now();
    double sort_time = chrono::duration<double, milli>(sort_end - sort_start).count();

    cout << "\n--- Sorting ---" << endl;

    cout << "First 5 sorted values:" << endl;
    for (size_t i = 0; i < 5 && i < sortedData.size(); i++)
    {
        cout << sortedData[i] << endl;
    }

    cout << "\nLast 5 sorted values:" << endl;
    for (size_t i = sortedData.size() - 5; i < sortedData.size(); i++)
    {
        cout << sortedData[i] << endl;
    }

    cout << "Sorting time: " << sort_time << " ms" << endl;
    csv << "Sorting Time (ms)," << sort_time << endl;

    // ============================================================
    // TASK 4: PEARSON CORRELATION
    // ============================================================

    auto corr_start = chrono::high_resolution_clock::now();

    double sumX = 0.0;
    double sumY = 0.0;
    double sumXY = 0.0;
    double sumX2 = 0.0;
    double sumY2 = 0.0;

    for (long long i = 0; i < N; i++)
    {
        double x = data[i];
        double y = dataY[i];

        sumX += x;
        sumY += y;
        sumXY += x * y;
        sumX2 += x * x;
        sumY2 += y * y;
    }

    double numerator = (N * sumXY) - (sumX * sumY);
    double denominator = sqrt(
        ((N * sumX2) - (sumX * sumX)) *
        ((N * sumY2) - (sumY * sumY))
    );

    double correlation = numerator / denominator;

    auto corr_end = chrono::high_resolution_clock::now();
    double corr_time = chrono::duration<double, milli>(corr_end - corr_start).count();

    cout << "\n--- Pearson Correlation ---" << endl;
    cout << "Correlation coefficient: " << correlation << endl;
    cout << "Correlation time: " << corr_time << " ms" << endl;

    csv << "Pearson Correlation," << correlation << endl;
    csv << "Correlation Time (ms)," << corr_time << endl;

    // ============================================================
    // TASK 5: MOVING AVERAGE
    // ============================================================

    auto ma_start = chrono::high_resolution_clock::now();

    int windowSize = 10;
    long long movingAverageCount = 0;
    vector<double> firstFiveMovingAverages;

    if (N >= windowSize)
    {
        double windowSum = 0.0;

        for (int i = 0; i < windowSize; i++)
        {
            windowSum += data[i];
        }

        firstFiveMovingAverages.push_back(windowSum / windowSize);
        movingAverageCount++;

        for (long long i = windowSize; i < N; i++)
        {
            windowSum += data[i];
            windowSum -= data[i - windowSize];

            double avg = windowSum / windowSize;

            if (firstFiveMovingAverages.size() < 5)
            {
                firstFiveMovingAverages.push_back(avg);
            }

            movingAverageCount++;
        }
    }

    auto ma_end = chrono::high_resolution_clock::now();
    double ma_time = chrono::duration<double, milli>(ma_end - ma_start).count();

    cout << "\n--- Moving Average ---" << endl;
    cout << "Window size: " << windowSize << endl;
    cout << "Total moving average values computed: " << movingAverageCount << endl;
    cout << "First 5 moving averages:" << endl;

    for (double avg : firstFiveMovingAverages)
    {
        cout << avg << endl;
    }

    cout << "Moving Average time: " << ma_time << " ms" << endl;

    csv << "Moving Average Window," << windowSize << endl;
    csv << "Moving Average Count," << movingAverageCount << endl;
    csv << "Moving Average Time (ms)," << ma_time << endl;

    // ============================================================
    // TASK 6: OUTLIER DETECTION
    // ============================================================

    auto outlier_start = chrono::high_resolution_clock::now();

    long long outlierCount = 0;
    vector<double> firstFiveOutliers;

    for (double value : data)
    {
        double zScore = (value - mean) / standardDeviation;

        if (abs(zScore) > 3.0)
        {
            outlierCount++;

            if (firstFiveOutliers.size() < 5)
            {
                firstFiveOutliers.push_back(value);
            }
        }
    }

    auto outlier_end = chrono::high_resolution_clock::now();
    double outlier_time = chrono::duration<double, milli>(outlier_end - outlier_start).count();

    cout << "\n--- Outlier Detection ---" << endl;
    cout << "Z-score threshold: |Z| > 3" << endl;
    cout << "Number of outliers: " << outlierCount << endl;

    cout << "First 5 outliers:" << endl;
    for (double value : firstFiveOutliers)
    {
        cout << value << endl;
    }

    cout << "Outlier Detection time: " << outlier_time << " ms" << endl;

    csv << "Outlier Count," << outlierCount << endl;
    csv << "Outlier Detection Time (ms)," << outlier_time << endl;

    // ============================================================
    // FIRST 5 RAW VALUES
    // ============================================================

    cout << "\nFirst 5 raw values:" << endl;
    for (size_t i = 0; i < 5 && i < data.size(); i++)
    {
        cout << data[i] << endl;
    }

    // ============================================================
    // TOTAL RUNTIME
    // ============================================================

    auto total_end = chrono::high_resolution_clock::now();
    double total_time = chrono::duration<double, milli>(total_end - total_start).count();

    cout << "\n--- Total Runtime ---" << endl;
    cout << "Total execution time: " << total_time << " ms" << endl;

    csv << "Total Execution Time (ms)," << total_time << endl;

    csv.close();

    cout << "\nResults saved to: " << csvPath << endl;

    return 0;
}