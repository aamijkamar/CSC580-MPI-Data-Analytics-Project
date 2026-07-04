#include <iostream>
#include <fstream>
#include <random>
#include <vector>
using namespace std;

int main()
{
    struct DatasetInfo {
        string filename;
        long long size;
    };

    vector<DatasetInfo> datasets = {
        {"C:\\MPI_Project\\data\\dataset_1M.bin", 1000000},
        {"C:\\MPI_Project\\data\\dataset_10M.bin", 10000000},
        {"C:\\MPI_Project\\data\\dataset_100M.bin", 100000000}
    };

    mt19937_64 rng(42);
    uniform_real_distribution<double> dist(0.0, 10000.0);

    for (auto d : datasets)
    {
        ofstream file(d.filename, ios::binary);

        if (!file)
        {
            cout << "Cannot create " << d.filename << endl;
            continue;
        }

        for (long long i = 0; i < d.size; i++)
        {
            double value = dist(rng);
            file.write(reinterpret_cast<char*>(&value), sizeof(double));
        }

        file.close();
        cout << "Created " << d.filename << " with " << d.size << " values." << endl;
    }

    return 0;
}