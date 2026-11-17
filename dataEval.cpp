#include <iostream>
#include <fstream>
#include <sstream>
#include <vector>
#include <algorithm>
#include <format>

using namespace std;

const int CLASSES = 10;
const int TRIALS = 5;
constexpr string LOCATION = "./CIFAR10/";

vector<string> splitString (string s) {
	stringstream ss(s);
	string el;
	vector<string> v;
	while(getline(ss,el,',')) {
		v.push_back(el);
	}
	return v;
}

struct Data {
	vector<vector<int>> CM; // matrix[n] is correct class n, matrix[n][o] is times it got confused with class o as top-1
	vector<vector<int>> TK; // matrix[n] is correct class, matrix[n][k] is times it was selected within top-k

	Data (string source) : CM(CLASSES, vector<int>(CLASSES, 0)), TK(CLASSES, vector<int>(CLASSES, 0)) {
		ifstream file(source);
		string s;
		getline(file,s); //first line is header

		while (getline(file, s)) {
			vector<string> l = splitString(s);
			try {
				int cor = stoi(l.at(0));

				vector<float> prob;
				for (int i = 1; i < l.size(); i++) {
					prob.push_back(stof(l.at(i)));
				}

				int maxVP = *max_element(prob.begin(), prob.end());
				float corVal = prob.at(cor);
				int cls = distance(prob.begin(), max_element(prob.begin(), prob.end()));

				CM[cor][cls]++;

				sort(prob.begin(), prob.end()); // smallest to largest
				for (int i = 0; i < prob.size(); i++) {
					if (prob.at(i) <= corVal) TK[cor][i]++;
				}

			} catch (const std::invalid_argument& e) {
			} catch (const std::out_of_range& e) {}
		}

		file.close();
	}
};


int main () {
	vector<Data> AE;
	vector<Data> CNN;
	for (int i = 0; i < TRIALS; i++) {
		Data a(format("{}{}/autoencoded_mlp_test_{}.csv",LOCATION,i+1,i+1));
		Data c(format("{}{}/cnn_test_{}.csv",LOCATION,i+1,i+1));
		AE.push_back(a);
		CNN.push_back(c);
	}

	vector<vector<int>> aeCM(CLASSES, vector<int>(CLASSES, 0));
    vector<vector<int>> aeTK(CLASSES, vector<int>(CLASSES, 0));
    vector<vector<int>> cnnCM(CLASSES, vector<int>(CLASSES, 0));
    vector<vector<int>> cnnTK(CLASSES, vector<int>(CLASSES, 0));

	for (Data d : AE) {
		for (int i = 0; i < d.CM.size(); i++) {
			for (int j = 0; j < d.CM.at(i).size(); j++) {
				aeCM[i][j]+= d.CM.at(i).at(j);
				aeTK[i][j]+= d.TK.at(i).at(j); // same size for TK
			}
		}
	}
	for (Data d : CNN) {
		for (int i = 0; i < d.CM.size(); i++) {
			for (int j = 0; j < d.CM.at(i).size(); j++) {
				cnnCM[i][j]+= d.CM.at(i).at(j);
				cnnTK[i][j]+= d.TK.at(i).at(j); // same size for TK
			}
		}
	}

	//Export each table as a file
	ofstream aeCMF(format("{}mlpCM.csv",LOCATION), ios::trunc);
	for (vector<int> v : aeCM) {
		string s;
		for (int i : v) s+= to_string(i) + ","; // extra , at end, doesn't matter
		s+= '\n';
		aeCMF << s;
	}
	aeCMF.close();

	ofstream aeTKF(format("{}mlpTK.csv",LOCATION), ios::trunc);
	for (vector<int> v : aeTK) {
		string s;
		for (int i : v) s+= to_string(i) + ","; // extra , at end, doesn't matter
		s+= '\n';
		aeTKF << s;
	}
	aeTKF.close();

	ofstream cnnCMF(format("{}cnnCM.csv",LOCATION), ios::trunc);
	for (vector<int> v : cnnCM) {
		string s;
		for (int i : v) s+= to_string(i) + ","; // extra , at end, doesn't matter
		s+= '\n';
		cnnCMF << s;
	}
	cnnCMF.close();

	ofstream cnnTKF(format("{}cnnTK.csv",LOCATION), ios::trunc);
	for (vector<int> v : cnnTK) {
		string s;
		for (int i : v) s+= to_string(i) + ","; // extra , at end, doesn't matter
		s+= '\n';
		cnnTKF << s;
	}
	cnnTKF.close();
	
	return 0;
}