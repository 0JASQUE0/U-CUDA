__device__ __host__ int dbscan(numb* data, numb* intervals, numb* helpfulArray,
	const size_t startDataIndex, const int amountOfPeaks, const int sizeOfHelpfulArray,
	const int idx, const numb eps, int* outData,
	const numb multPeak, const numb multInterval, const size_t helpfulStartIndex)
{
	// helpfulArray may have its own per-thread stride: the peak buffers are
	// sized by max_amount_of_peaks in the 2D path, the scratch needs twice that
	// (labels + traversal stack). (size_t)-1 = legacy, shares startDataIndex.
	const size_t hBase = (helpfulStartIndex == (size_t)-1) ? startDataIndex : helpfulStartIndex;
	// Если пиков 0 или 1 - даже не обрабатываем эти случаи

	if (amountOfPeaks == -1)
		return -1;

	if (amountOfPeaks == 0)
		return 0;

	if (amountOfPeaks == 1)
		return 1;

	//if (amountOfPeaks >= 3600)
	//	return 0;

	int cluster = 0;

	//for (int i = 0; i < amountOfPeaks; i++) {
	//	helpfulArray[startDataIndex + i] = (int)(100*sqrt(data[startDataIndex + i] * data[startDataIndex + i] + intervals[startDataIndex + i] * intervals[startDataIndex + i]));
	//}

	// Одномерный случай. Нулевой множитель схлопывает свою ось в константу, и
	// расстояние вырождается в модуль разности по второй оси — а это задача, которую
	// ucuda_components_1d решает сортировкой за O(P log P) вместо O(P^2).
	//
	// Случай не экзотический, а ДЕФОЛТНЫЙ: mult_interval = 0 в configCUDA.h, то есть
	// период по умолчанию меряется только по значениям пиков, межпиковый интервал не
	// участвует. Когда нулевые оба множителя, все точки садятся в начало координат —
	// ветка отвечает «один кластер», что и есть верный ответ.
	//
	// scratch — helpfulArray: обход сюда не заходит, значит метки и стек не нужны, а
	// места (sizeOfHelpfulArray >= amountOfPeaks) хватает с запасом. Сами буферы пиков
	// не трогаем: сортируется копия, масштабированная при копировании.
	//
	// Ветка стоит ДО обнуления и масштабирования общего пути: раньше оба шли первыми,
	// и одномерный путь платил за обнуление всего helpfulArray (2 * max_amount_of_peaks
	// = 5000 элементов на поток при сотне пиков) и за запись масштабированных пиков на
	// место, хотя не нуждался ни в том, ни в другом. Это была треть простоя ядра
	// (ncu, БД 2D 256x256 float: lg_throttle на записях); БД 2D целиком 0.64 -> 0.56 с,
	// результат бит-в-бит.
	if (multPeak == 0 || multInterval == 0) {
		const bool byPeak = (multInterval == 0);
		const numb* axis = byPeak ? (data + startDataIndex) : (intervals + startDataIndex);
		return ucuda_components_1d(axis, helpfulArray + hBase, amountOfPeaks, eps,
		                           byPeak ? multPeak : multInterval);
	}

	// Масштабирование осей признаков перед кластеризацией. Раньше здесь стояли
	// constexpr mult_peak / mult_interval из configCUDA.h — теперь множители
	// приходят аргументами, чтобы каждая 2D-диаграмма могла настроить их сама
	// (дефолты в объявлении dbscanCUDA — те же константы, поэтому legacy-путь
	// hostLibrary.cu ведёт себя как прежде).
	for (size_t i = 0; i < amountOfPeaks; i++) {
		data[startDataIndex + i] = data[startDataIndex + i] * multPeak;
		intervals[startDataIndex + i] = intervals[startDataIndex + i] * multInterval;
	}

	// Обнуляются только метки [0, amountOfPeaks): вторая половина helpfulArray — стек
	// обхода, он пишется (sp++) раньше, чем читается (--sp), и обнулять его незачем.
	for (int i = 0; i < amountOfPeaks; ++i)
		helpfulArray[hBase + i] = 0;

	// Ёмкость стека обхода. Пока инвариант про две половины helpfulArray
	// выполняется, sp < stackCap истинно всегда и проверка ничего не меняет;
	// если инвариант когда-нибудь сломается, мы потеряем соседа вместо записи
	// в ячейку соседней системы.
	const int stackCap = sizeOfHelpfulArray - amountOfPeaks;

	// Порог сравниваем в квадрате — см. distance2.
	const numb eps2 = eps * eps;

	// Обход: каждая непосещённая точка заводит кластер и разворачивается до
	// опустошения стека.
	//
	// Раньше здесь был ОДИН цикл на amountOfPeaks итераций, а стек писался по
	// индексу точки (helpfulArray[... + amountOfPeaks + k] = k), но читался по
	// глубине (... + amountOfPeaks + NumNeibor - 1): клали в одну ячейку, а
	// доставали из другой. Совпадало это лишь случайно, обход обычно вычитывал
	// ноль и топтался по точке 0, часть соседей не разворачивалась никогда, а
	// точку k = 0 нельзя было поставить в очередь в принципе — её "0" в стеке
	// неотличим от пустой ячейки. Пока пиков мало, расхождение маскировалось;
	// на режимах с большим их числом количество кластеров выходило произвольным.
	for (int i = 0; i < amountOfPeaks; i++) {
		if (helpfulArray[hBase + i] != 0) continue;   // уже в кластере

		++cluster;
		helpfulArray[hBase + i] = cluster;

		int sp  = 0;    // глубина стека
		int cur = i;    // точка, соседей которой разворачиваем
		for (;;) {
			// Координаты cur инвариантны по всему внутреннему циклу, но сами по себе из
			// глобальной памяти не выносятся: data, intervals и helpfulArray — все numb*,
			// компилятор обязан считать их потенциально алиасящимися, а цикл в helpfulArray
			// ПИШЕТ. Из-за этого обе координаты перечитывались на каждой итерации — две
			// лишние загрузки из DRAM на сравнение. Явные локальные копии это снимают
			// (замер: 1.18x всему ядру dbscan при ~366 пиках на ячейку).
			const numb curX = data[startDataIndex + cur];
			const numb curY = intervals[startDataIndex + cur];
			// k идёт по ВСЕМ пикам. Раньше стояло `k < amountOfPeaks - 1`: последний пик
			// не мог стать ничьим соседом, всегда заводил собственный кластер, и это
			// компенсировалось вычитанием единицы из ответа. Компенсация давала верное
			// число только когда последний пик был изолирован; если он примыкал к уже
			// найденному кластеру — период завышался на единицу, а если СВЯЗЫВАЛ два
			// кластера — ещё и мешал им слиться.
			for (int k = 0; k < amountOfPeaks; k++) {
				if (cur == k || helpfulArray[hBase + k] != 0) continue;
				if (distance2(curX, curY,
					data[startDataIndex + k], intervals[startDataIndex + k]) < eps2) {
					helpfulArray[hBase + k] = cluster;
					if (sp < stackCap)
						helpfulArray[hBase + amountOfPeaks + sp++] = (numb)k;
				}
			}
			if (sp == 0) break;
			cur = (int)helpfulArray[hBase + amountOfPeaks + --sp];
		}
	}

	// Возвращаем число кластеров как есть. Прежнее "- 1" компенсировало исключение
	// последнего пика из внутренних циклов; теперь исключения нет, и вычитать нечего.
	return cluster;
}

// Глобальная функция DBSCAN

#if !defined(UCUDA_PRUNE_KERNELS) || defined(UCUDA_KEEP_dbscanCUDA)
__global__ void dbscanCUDA(numb* data, const size_t sizeOfBlock, const int amountOfBlocks,
	const int* amountOfPeaks, numb* intervals, numb* helpfulArray,
	const numb eps, int* outData,
	const numb multPeak, const numb multInterval,
	const size_t peakStride, const size_t helpfulStride)
{
	// Вычисляем индекс потока, в котором находимся в даный момент
	int idx = threadIdx.x + blockIdx.x * blockDim.x;
	if (idx >= amountOfBlocks)		// Если существует поток с большим индексом, чем требуется - сразу завершаем его
		return;

	// Коды режима (REGIME_*) проносим в outData как есть: на 2D-карте -1
	// означает fixed point, 0 — unbound, N > 0 — период (число кластеров).
	if (amountOfPeaks[idx] == REGIME_FIXED_POINT)
	{
		outData[idx] = REGIME_FIXED_POINT;
		return;
	}

	if (amountOfPeaks[idx] == REGIME_UNBOUND || amountOfPeaks[idx] == REGIME_CANCELLED)
	{
		outData[idx] = amountOfPeaks[idx];
		return;
	}

	// --- Применяем алгоритм dbscan к каждой системе
	// Strides of 0 mean "peaks live in the trajectory buffers" (legacy).
	const size_t pStride = (peakStride    != 0) ? peakStride    : sizeOfBlock;
	const size_t hStride = (helpfulStride != 0) ? helpfulStride : sizeOfBlock;

	outData[idx] = dbscan(data, intervals, helpfulArray, idx * pStride, amountOfPeaks[idx], (int)hStride, idx, eps, outData, multPeak, multInterval, idx * hStride);
}
#endif

// Наибольшее число пиков в куске (REGIME_* < 0 не мешают: *out обнулён хостом). Хост
// читает его перед dbscanWarpCUDA, чтобы выбрать ёмкость буфера в shared memory.
#if !defined(UCUDA_PRUNE_KERNELS) || defined(UCUDA_KEEP_ucudaMaxPeaksCUDA)
__global__ void ucudaMaxPeaksCUDA(const int* amountOfPeaks, const int n, int* out)
{
	int m = 0;
	for (int i = threadIdx.x + blockIdx.x * blockDim.x; i < n; i += blockDim.x * gridDim.x)
		m = max(m, amountOfPeaks[i]);
	for (int o = 16; o > 0; o >>= 1) m = max(m, __shfl_down_sync(0xffffffffu, m, o));
	if ((threadIdx.x & 31) == 0 && m > 0) atomicMax(out, m);
}
#endif

// Одномерная ветка dbscan() (multPeak == 0 || multInterval == 0) — по ВАРПУ на ячейку.
//
// В dbscanCUDA ячейку ведёт один поток: копия пиков и пирамидальная сортировка идут по
// глобальной памяти, у соседних потоков варпа адреса отстоят на целую строку пиков, и
// ядро стоит на памяти (ncu: lg_throttle + long_scoreboard ~99% простоя). Здесь пики
// ячейки лежат подряд, варп грузит их объединённо в shared, сортирует битонически и
// считает разрывы >= eps всеми 32 дорожками. Отсортированный ряд тот же, что у
// ucuda_heapsort, поэтому и число кластеров совпадает бит-в-бит (сверено на 16384
// ячейках, float и double). Замер (RTX 2060, синтетика): 100-300 пиков на ячейку —
// x43 float / x14 double, 2000-2500 — x14 / x5.
//
// cap — ёмкость строки shared на варп (степень двойки >= max числа пиков в куске, см.
// ucudaMaxPeaksCUDA); dynamic shared = warpsPerBlock * cap * sizeof(numb). Ячейка, где
// пиков больше cap, уходит на прежний путь силами одной дорожки — запасной случай.
// Двумерная ветка (оба множителя ненулевые) сюда не ходит: хост зовёт dbscanCUDA.
__device__ __forceinline__ numb ucudaPosInf()
{
	return sizeof(numb) == 8 ? (numb)__longlong_as_double(0x7ff0000000000000LL)
	                         : (numb)__int_as_float(0x7f800000);
}

#if !defined(UCUDA_PRUNE_KERNELS) || defined(UCUDA_KEEP_dbscanWarpCUDA)
__global__ void dbscanWarpCUDA(const numb* data, const int amountOfBlocks,
	const int* amountOfPeaks, const numb* intervals, numb* helpfulArray,
	const numb eps, int* outData, const numb multPeak, const numb multInterval,
	const size_t peakStride, const size_t helpfulStride, const int cap)
{
	extern __shared__ unsigned char ucudaDbscanSmem[];
	numb* sh = reinterpret_cast<numb*>(ucudaDbscanSmem) + (size_t)(threadIdx.x >> 5) * cap;
	const int lane = threadIdx.x & 31;
	const int cell = (int)((blockIdx.x * (size_t)blockDim.x + threadIdx.x) >> 5);
	if (cell >= amountOfBlocks) return;   // весь варп разом: cell одинаков на варп

	const int P = amountOfPeaks[cell];
	// Коды режима и вырожденные случаи — как в dbscanCUDA / dbscan().
	if (P == REGIME_FIXED_POINT || P == REGIME_UNBOUND || P == REGIME_CANCELLED) { if (lane == 0) outData[cell] = P; return; }
	if (P == 1) { if (lane == 0) outData[cell] = 1; return; }

	const bool byPeak = (multInterval == 0);
	const numb* axis  = (byPeak ? data : intervals) + (size_t)cell * peakStride;
	const numb  scale = byPeak ? multPeak : multInterval;
	if (P > cap) {
		if (lane == 0)
			outData[cell] = ucuda_components_1d(axis, helpfulArray + (size_t)cell * helpfulStride, P, eps, scale);
		return;
	}

	// Хвост до степени двойки — +inf: уходит в конец и в подсчёт разрывов не попадает.
	int n = 2;
	while (n < P) n <<= 1;
	const numb inf = ucudaPosInf();
	for (int i = lane; i < n; i += 32) sh[i] = (i < P) ? axis[i] * scale : inf;
	__syncwarp();

	for (int k = 2; k <= n; k <<= 1) {
		for (int j = k >> 1; j > 0; j >>= 1) {
			for (int i = lane; i < n; i += 32) {
				const int ixj = i ^ j;
				if (ixj > i) {
					const numb a = sh[i], b = sh[ixj];
					const bool up = (i & k) == 0;
					if (up ? (b < a) : (a < b)) { sh[i] = b; sh[ixj] = a; }
				}
			}
			__syncwarp();
		}
	}

	// Тот же порог, что в ucuda_components_1d: `!(gap < eps)`, включая строгость.
	int gaps = 0;
	for (int i = 1 + lane; i < P; i += 32)
		if (!(sh[i] - sh[i - 1] < eps)) ++gaps;
	for (int o = 16; o > 0; o >>= 1) gaps += __shfl_down_sync(0xffffffffu, gaps, o);
	if (lane == 0) outData[cell] = gaps + 1;
}
#endif

// Union-find для dbscanWarp2DCUDA: корень — элемент, который указывает сам на себя.
// Дорожки варпа сливают компоненты одновременно; atomicCAS вешает БОЛЬШИЙ корень под
// меньший, только если он всё ещё корень, поэтому циклов нет, а гонка лишь повторяет
// попытку. Итог (число корней) от порядка слияний не зависит.
__device__ __forceinline__ int ucudaUfFind(volatile int* par, int a)
{
	// Сжатие путей делением пополам (как в ECL-CC): каждый пройденный узел перевешивается
	// на деда. Безопасно при параллельных слияниях: родитель всегда меньше потомка (слияние
	// вешает больший корень под меньший), и перевешивание лишь укорачивает путь к тому же
	// корню. Без него в плотном кластере (тысячи пиков в пределах eps — точка покоя во
	// float, где шум не даёт сработать eps_fixed_point) деревья вытягивались в цепочки.
	int curr = par[a];
	if (curr != a) {
		int next, prev = a;
		while (curr > (next = par[curr])) {
			par[prev] = next;
			prev = curr;
			curr = next;
		}
	}
	return curr;
}

__device__ __forceinline__ void ucudaUfUnite(int* par, int a, int b)
{
	for (;;) {
		a = ucudaUfFind(par, a);
		b = ucudaUfFind(par, b);
		if (a == b) return;
		if (a > b) { const int t = a; a = b; b = t; }
		if (atomicCAS(&par[b], b, a) == b) return;
	}
}

// Двумерная ветка dbscan() (оба множителя ненулевые) — по ВАРПУ на ячейку.
//
// dbscan() считает здесь компоненты связности графа «distance2 < eps^2» обходом за
// O(P^2) сравнений одним потоком по глобальной памяти. Тут: пары (пик, интервал),
// умноженные на множители, грузятся в shared, сортируются по первой координате, и каждая
// дорожка сравнивает свою точку только с соседями по сортировке, пока dx*dx < eps^2
// (дальше по сортировке dx только растёт, а distance2 >= dx*dx и после округления, так что
// ни одной связи не теряется). Связи сливаются в union-find; кластеров столько, сколько
// корней. Набор связей тот же — то же distance2 над теми же произведениями, — значит и
// число кластеров совпадает с dbscan() бит-в-бит.
//
// Сортировка — битоническая сеть «с переворотом»: все компараторы кладут меньшее на
// меньший индекс, поэтому элементы за концом ряда ведут себя как +inf и в памяти не нужны
// (без добивки до степени двойки).
//
// cap — ёмкость строки shared на варп в элементах (>= max числа пиков в куске); строка —
// x[cap], y[cap] (numb) и par[cap] (int). cap == 0 — shared не хватило: те же шаги идут
// по глобальной памяти, сортировка на месте в буферах пиков (после DBSCAN их никто не
// читает), par — в helpfulArray. Ячейка с пиками больше cap — тоже по глобальной памяти.
#if !defined(UCUDA_PRUNE_KERNELS) || defined(UCUDA_KEEP_dbscanWarp2DCUDA)
__global__ void dbscanWarp2DCUDA(numb* data, const int amountOfBlocks,
	const int* amountOfPeaks, numb* intervals, numb* helpfulArray,
	const numb eps, int* outData, const numb multPeak, const numb multInterval,
	const size_t peakStride, const size_t helpfulStride, const int cap)
{
	extern __shared__ unsigned char ucudaDbscanSmem[];
	const int lane = threadIdx.x & 31;
	const int warp = threadIdx.x >> 5;
	const int cell = (int)((blockIdx.x * (size_t)blockDim.x + threadIdx.x) >> 5);
	if (cell >= amountOfBlocks) return;

	const int P = amountOfPeaks[cell];
	if (P == REGIME_FIXED_POINT || P == REGIME_UNBOUND || P == REGIME_CANCELLED) { if (lane == 0) outData[cell] = P; return; }
	if (P == 1) { if (lane == 0) outData[cell] = 1; return; }

	numb* gx = data      + (size_t)cell * peakStride;
	numb* gy = intervals + (size_t)cell * peakStride;
	numb* x; numb* y; int* par;
	if (P <= cap) {
		numb* base = reinterpret_cast<numb*>(ucudaDbscanSmem) + (size_t)warp * cap * 2;
		x = base;
		y = base + cap;
		par = reinterpret_cast<int*>(reinterpret_cast<numb*>(ucudaDbscanSmem) + (size_t)(blockDim.x >> 5) * cap * 2)
		    + (size_t)warp * cap;
	}
	else {
		x = gx;
		y = gy;
		par = reinterpret_cast<int*>(helpfulArray + (size_t)cell * helpfulStride);
	}
	for (int i = lane; i < P; i += 32) {
		x[i] = gx[i] * multPeak;
		y[i] = gy[i] * multInterval;
		par[i] = i;
	}
	__syncwarp();

	// Битоническая сеть «с переворотом», компараторы (i, p), i < p, меньшее — на i.
	int n = 2;
	while (n < P) n <<= 1;
	for (int k = 2; k <= n; k <<= 1) {
		const int half = k >> 1;
		for (int t = lane; t < (n >> 1); t += 32) {
			const int off = t & (half - 1);
			const int i = (t - off) * 2 + off;
			const int p = i + (k - 1 - 2 * off);
			if (p < P && x[p] < x[i]) {
				const numb tx = x[i], ty = y[i];
				x[i] = x[p]; y[i] = y[p]; x[p] = tx; y[p] = ty;
			}
		}
		__syncwarp();
		for (int j = half >> 1; j > 0; j >>= 1) {
			for (int t = lane; t < (n >> 1); t += 32) {
				const int off = t & (j - 1);
				const int i = (t - off) * 2 + off;
				const int p = i + j;
				if (p < P && x[p] < x[i]) {
					const numb tx = x[i], ty = y[i];
					x[i] = x[p]; y[i] = y[p]; x[p] = tx; y[p] = ty;
				}
			}
			__syncwarp();
		}
	}

	const numb eps2 = eps * eps;
	for (int i = lane; i < P; i += 32) {
		const numb xi = x[i], yi = y[i];
		for (int j = i + 1; j < P; ++j) {
			const numb dx = x[j] - xi;
			if (dx * dx >= eps2) break;
			if (distance2(xi, yi, x[j], y[j]) < eps2) ucudaUfUnite(par, i, j);
		}
	}
	__syncwarp();

	int roots = 0;
	for (int i = lane; i < P; i += 32)
		if (par[i] == i) ++roots;
	for (int o = 16; o > 0; o >>= 1) roots += __shfl_down_sync(0xffffffffu, roots, o);
	if (lane == 0) outData[cell] = roots;
}
#endif

// ПРИМЕЧАНИЕ: здесь были dbscan_optimized (Spatial Hashing + Stack DFS) и
// ядро dbscanCUDA_optimized. Удалены как мёртвый код: единственная ссылка на
// них — закомментированный вызов в hostLibrary.cu, рабочий 2D-путь идёт через
// dbscanCUDA -> dbscan. Именно они держали per-thread массивы
// int next[max_amount_of_peaks] / labels[max_amount_of_peaks], поэтому после
// удаления max_amount_of_peaks больше НЕ бьёт по local memory и occupancy —
// он ограничивает только число пиков в peakFinder и размеры device-буферов.

// ДАУ (X = [x; z]): касательные векторы LLE/LS — только по первым UCUDA_LYAP_NX компонентам.
// Норма и Грам-Шмидт — по x; после каждой постановки клона x + eps*v его z проецируется на
// связь (ucudaDaeProject). Без макроса (ОДУ) — все переменные, текст прежний.
#ifdef UCUDA_LYAP_NX
#define UCUDA_LYAP_K(n) (UCUDA_LYAP_NX)
// Клон ДАУ: z берётся с траектории x (предиктор) и решается из g(y_x, z) = 0 — тело метода ДАУ
// при h = 0 делает ровно это (codegen_dae_scheme). Без проекции методы, берущие f(x_n, z_n),
// начинали бы блок с рассогласованной z, и показатели смещались на O(h/NT).
__device__ __host__ inline void ucudaDaeProject(numb* y, const numb* x, UCUDA_TP(const numb ucuda_t) const numb* a, int n)
{
	for (int i = UCUDA_LYAP_NX; i < n; ++i)
		y[i] = x[i];
	calculateDiscreteModel(y, UCUDA_TA(ucuda_t) a, (numb)0);
}
#else
#define UCUDA_LYAP_K(n) (n)
#endif

// Ядро для LLE
// LLEKernelCUDA (Wolf/Benettin) под NVRTC ВКЛЮЧЁН — curand_kernel.h теперь
// доступен из cudaLibrary.cuh. Всё что после этого kernel'а (LLE_IC, LS,
// dbscan, fastSynchro и пр.) остаётся под гардом, потому что не требуется
// для текущих режимов engine'а и может нести host-only зависимости.
#if !defined(UCUDA_PRUNE_KERNELS) || defined(UCUDA_KEEP_LLEKernelCUDA)
__global__ void LLEKernelCUDA(
	const int		nPts,
	const int		nPtsLimiter,
	const numb	NT,
	const numb	tMax,
	const int		sizeOfBlock,
	const int		amountOfCalculatedPoints,
	const size_t		amountOfPointsForSkip,
	const int		dimension,
	numb*			ranges,
	const numb	h,
	const numb	eps,
	int*			indicesOfMutVars,
	numb*			initialConditions,
	const int		amountOfInitialConditions,
	const numb*	values,
	const int		amountOfValues,
	const int		amountOfIterations,
	const int		preScaller,
	const int		writableVar,
	const numb	maxValue,
	numb*			resultArray,
	const int		hSweepAxis,
	const numb	transientTime,
	const int		logAxisMask,
	const volatile int* cancelFlag,
	int*			progressCounter,
	const int		progressStride,
	const numb	vectorTransient)
{
	extern __shared__ numb s[];
	numb* x = s + threadIdx.x * amountOfInitialConditions;
	numb* y = s + (blockDim.x + threadIdx.x) * amountOfInitialConditions;
	numb* z = s + (2 * blockDim.x + threadIdx.x) * amountOfInitialConditions;
	numb* localValues = s + (3 * blockDim.x * amountOfInitialConditions) + (threadIdx.x * amountOfValues);

	int idx = threadIdx.x + blockIdx.x * blockDim.x;

	if (idx >= nPtsLimiter)
		return;

	// Per-thread h override for a dt-sweep axis; falls back to the uniform
	// launch-wide h otherwise (identical to the pre-dt-sweep behaviour).
	numb h_local = h;
	if (hSweepAxis == 0)
		h_local = ((logAxisMask >> 0) & 1) ? getValueByIdx_log(amountOfCalculatedPoints + idx, nPts, ranges[0], ranges[1], 0)
		                                    : getValueByIdx(amountOfCalculatedPoints + idx, nPts, ranges[0], ranges[1], 0);
	else if (hSweepAxis == 1)
		h_local = ((logAxisMask >> 1) & 1) ? getValueByIdx_log(amountOfCalculatedPoints + idx, nPts, ranges[2], ranges[3], 1)
		                                    : getValueByIdx(amountOfCalculatedPoints + idx, nPts, ranges[2], ranges[3], 1);

	// tMax/NT (# of NT-blocks) stays host-computed & uniform -- it's h-independent.
	// Steps per block come from ucuda_steps_per_block (configCUDA.h), rounded to
	// nearest in both branches: (size_t)(NT/h) lost a step whenever NT/h landed just
	// below an integer in double (0.1/0.005 = 19.999...), ceil gained one just above.
	// A block then lasts k*h, not exactly NT, so the sum below is divided by the time
	// actually integrated (sizeOfBlock*k*h), not by tMax. Skip-steps (transient/h)
	// are recomputed per-thread only when swept; an off-by-one there doesn't bias.
	size_t amountOfNTPoints = (size_t)ucuda_steps_per_block(NT, h_local);

	// Degenerate/zero step, or NT shorter than half a step: no block to integrate.
	// Flag the point as unusable instead of crashing/hanging the thread.
	// nan("") (CUDA math API function), not the NAN macro -- NVRTC doesn't
	// pull in <math.h> here, so the macro is undefined even though builtin
	// device functions like sqrt/pow/log (used elsewhere in this file) are.
	if (h_local <= 0 || amountOfNTPoints == 0) {
		resultArray[idx] = nan("");
		return;
	}
	// The loop adds one more step after its iterations (see ucuda_steps_per_block),
	// so a block of amountOfNTPoints steps is amountOfNTPoints - 1 iterations.
	const size_t blockIters = amountOfNTPoints > 0 ? amountOfNTPoints - 1 : 0;

	// Транзиент — ровно round(transientTime / h) шагов, как блоки (ucuda_steps_per_block), в свипе
	// по h и без него одинаково. loopCalculateDiscreteModel_int делает после цикла ещё шаг, поэтому
	// ниже он зовётся с amountOfPointsForSkip_local - 1 итерациями; раньше транзиент шёл на шаг
	// дольше заданного, и клоны стартовали в другой фазе, чем у адаптивного шага (T0 ровно).
	(void)amountOfPointsForSkip;
	// Транзиент касательных векторов: первые warmBlocks блоков клоны перенормируются, но их
	// растяжение в сумму не идёт — пока рамка выравнивается, в ней копится ln(1/c) от
	// случайного начального направления, и показатель зависел бы от него как ~ln(1/c)/tMax.
	const int warmBlocks = vectorTransient > 0 ? (int)ucuda_steps_per_block(vectorTransient, NT) : 0;
	size_t amountOfPointsForSkip_local = (size_t)ucuda_steps_per_block(transientTime, h_local);

	for (int i = 0; i < amountOfInitialConditions; ++i)
		x[i] = initialConditions[i];

	for (int i = 0; i < amountOfValues; ++i)
		localValues[i] = values[i];

	if (par_or_var == 1) {
		for (int i = 0; i < dimension; ++i) {
			if (i == hSweepAxis) continue;
			bool isLog = (logAxisMask >> i) & 1;
			localValues[indicesOfMutVars[i]] = isLog ? getValueByIdx_log(amountOfCalculatedPoints + idx, nPts, ranges[i * 2], ranges[i * 2 + 1], i)
			                                          : getValueByIdx(amountOfCalculatedPoints + idx, nPts, ranges[i * 2], ranges[i * 2 + 1], i);
		}
	}
	else if (par_or_var == 0) {
		for (int i = 0; i < dimension; ++i) {
			if (i == hSweepAxis) continue;
			bool isLog = (logAxisMask >> i) & 1;
			x[indicesOfMutVars[i]] = isLog ? getValueByIdx_log(amountOfCalculatedPoints + idx, nPts, ranges[i * 2], ranges[i * 2 + 1], i)
			                                : getValueByIdx(amountOfCalculatedPoints + idx, nPts, ranges[i * 2], ranges[i * 2 + 1], i);
		}
	}
	else if (par_or_var == 2) {
		// Host never combines mixed param/IC (par_or_var==2) with an h-axis in the
		// same request (see run_lle_2d/run_ls_2d) -- this branch is unaffected.
		x[indicesOfMutVars[0]]           = ((logAxisMask >> 0) & 1) ? getValueByIdx_log(amountOfCalculatedPoints + idx, nPts, ranges[0], ranges[1], 0)
		                                                             : getValueByIdx(amountOfCalculatedPoints + idx, nPts, ranges[0], ranges[1], 0);
		localValues[indicesOfMutVars[1]] = ((logAxisMask >> 1) & 1) ? getValueByIdx_log(amountOfCalculatedPoints + idx, nPts, ranges[2], ranges[3], 1)
		                                                             : getValueByIdx(amountOfCalculatedPoints + idx, nPts, ranges[2], ranges[3], 1);
	}

	// Тики считаем только по ведущей траектории x: возмущённая y идёт
	// тем же числом шагов, и считать её значило бы удвоить ожидаемый итог.
	// Отмена же передаётся в оба цикла.
	int ticks = 0;
	const size_t totalSteps = amountOfPointsForSkip_local + (size_t)(sizeOfBlock + warmBlocks) * (size_t)amountOfNTPoints;

#ifdef UCUDA_LYAP_NX
	calculateDiscreteModel(x, UCUDA_TA((numb)0) localValues, (numb)0);   // ДАУ: z0 на связь при параметрах точки
#endif
	UCUDA_NVAR(ucudaStep, 0)   // номер шага основной траектории; клоны начинают блок с ним же
	int flag = amountOfPointsForSkip_local == 0 ? 1
		: loopCalculateDiscreteModel_int(x, localValues, h_local, amountOfPointsForSkip_local - 1, amountOfInitialConditions, 1, 0, maxValue, nullptr, idx * sizeOfBlock,
		1, cancelFlag, progressCounter, progressStride, &ticks UCUDA_NA(&ucudaStep));

	if (flag == 0 || flag == REGIME_CANCELLED) {
		resultArray[idx] = ucudaNoDataValue(flag);
		ucudaProgressTopUp(progressCounter, progressStride, totalSteps, ticks);
		return;
	}

	//if (flag == -1) {
	//	resultArray[idx] = -999;
	//	return;
	//}

	// Общий seed для всех потоков + номер подпоследовательности = глобальный индекс точки.
	// idx как seed давал коррелирующие потоки у соседних точек сетки —
	// curand гарантирует независимость подпоследовательностей при общем seed,
	// а не при разных seed'ах (см. NVIDIA curand guide, "Choosing Seed values").
	const unsigned long long ppSeed = 1234567891ULL;
	curandState_t state;

	curand_init(ppSeed, (unsigned long long)amountOfCalculatedPoints + idx, 0, &state);

	for (int i = 0; i < amountOfInitialConditions; ++i)
	{
		z[i] = 0;
	}

	numb zPower = 0;
	for (int i = 0; i < UCUDA_LYAP_K(amountOfInitialConditions); ++i)
	{
		z[i] = curand_uniform(&state) - (numb)0.5;
		zPower += z[i] * z[i];
	}

	zPower = sqrt(zPower);

	for (int i = 0; i < amountOfInitialConditions; i++)
	{
		z[i] /= zPower;
	}

	//Calculating

	for (int i = 0; i < amountOfInitialConditions; ++i) {
		y[i] = z[i] * eps + x[i];
	}
#ifdef UCUDA_LYAP_NX
	ucudaDaeProject(y, x, UCUDA_TA((numb)ucudaStep * h_local) localValues, amountOfInitialConditions);
#endif

	numb result = 0;
	size_t sinceTick = 0, sinceCancel = 0;   // прогресс и Stop по NT-блокам — см. ucudaBlockSignals
	const numb invEps = (numb)1.0 / eps;

	for (int i = 0; i < warmBlocks + sizeOfBlock; ++i)
	{
		//bool flag = loopCalculateDiscreteModel(x, localValues, h, amountOfNTPoints, amountOfInitialConditions, 1, 0, maxValue, nullptr, idx * sizeOfBlock);
		//if (!flag) { resultArray[idx] = 0; result;/* goto Error;*/ }

		//flag = loopCalculateDiscreteModel(y, localValues, h, amountOfNTPoints, amountOfInitialConditions, 1, 0, maxValue, nullptr, idx * sizeOfBlock);
		//if (!flag) { resultArray[idx] = 0; result;/* goto Error; */ }
		UCUDA_NVAR(ucudaClone, ucudaStep)
		flag = loopCalculateDiscreteModel_int(x, localValues, h_local, blockIters, amountOfInitialConditions, 1, 0, maxValue, nullptr, idx * sizeOfBlock,
			1, nullptr, nullptr, 0, nullptr UCUDA_NA(&ucudaStep));
		if (flag != 0 && ucudaBlockSignals(cancelFlag, progressCounter, progressStride, amountOfNTPoints, sinceTick, sinceCancel, ticks))
			flag = REGIME_CANCELLED;

		if (flag == 0 || flag == REGIME_CANCELLED) {
			resultArray[idx] = ucudaNoDataValue(flag);
			ucudaProgressTopUp(progressCounter, progressStride, totalSteps, ticks);
			return;
		}

		flag = loopCalculateDiscreteModel_int(y, localValues, h_local, blockIters, amountOfInitialConditions, 1, 0, maxValue, nullptr, idx * sizeOfBlock,
			1, nullptr, nullptr, 0, nullptr UCUDA_NA(&ucudaClone));

		if (flag == 0 || flag == REGIME_CANCELLED) {
			resultArray[idx] = ucudaNoDataValue(flag);
			ucudaProgressTopUp(progressCounter, progressStride, totalSteps, ticks);
			return;
		}

		numb tempData = 0;
		numb tempData2 = 0;

		for (int l = 0; l < UCUDA_LYAP_K(amountOfInitialConditions); ++l) {
			tempData2 = invEps * (x[l] - y[l]);
			tempData += tempData2 * tempData2;

			//tempData2 =  (x[l] - y[l])* ((numb)1.0 / eps);
			//tempData += tempData2 * tempData2;
		}

		tempData = sqrt(tempData);

		// Only a clone that has merged with the orbit (d = 0) or overflowed is lost. A small d is
		// a strong but valid contraction: lambda*NT = ln d may be far below ln 1e-14.
		if (!(tempData > (numb)1e-300) || isinf(tempData)) {
			resultArray[idx] = nan("");
			ucudaProgressTopUp(progressCounter, progressStride, totalSteps, ticks);
			return;
		}
		if (i >= warmBlocks) result += log(tempData);
		tempData = (1 / tempData);
		for (int j = 0; j < amountOfInitialConditions; ++j) {
			y[j] = (numb)(x[j] - ((x[j] - y[j]) * tempData));
		}
#ifdef UCUDA_LYAP_NX
		ucudaDaeProject(y, x, UCUDA_TA((numb)ucudaStep * h_local) localValues, amountOfInitialConditions);
#endif
	}

	resultArray[idx] = result / ((numb)sizeOfBlock * (numb)amountOfNTPoints * h_local);
	ucudaProgressTopUp(progressCounter, progressStride, totalSteps, ticks);
}
#endif

// Всё что ниже остаётся отрезано от NVRTC — engine эти kernel'ы не зовёт,
// а часть из них содержит host-only зависимости или ещё не верифицирована
// под NVRTC. По мере необходимости (LS, dbscan и др.) — снимать гард точечно.
#ifndef __CUDACC_RTC__

// Ядро для LLE (IC)
#if !defined(UCUDA_PRUNE_KERNELS) || defined(UCUDA_KEEP_LLEKernelICCUDA)
__global__ void LLEKernelICCUDA(
	const int		nPts,
	const int		nPtsLimiter,
	const numb	NT,
	const numb	tMax,
	const int		sizeOfBlock,
	const int		amountOfCalculatedPoints,
	const size_t		amountOfPointsForSkip,
	const int		dimension,
	numb*			ranges,
	const numb	h,
	const numb	eps,
	int*			indicesOfMutVars,
	numb*			initialConditions,
	const int		amountOfInitialConditions,
	const numb*	values,
	const int		amountOfValues,
	const int		amountOfIterations,
	const int		preScaller,
	const int		writableVar,
	const numb	maxValue,
	numb*			resultArray)
{
	extern __shared__ numb s[];
	numb* x = s + threadIdx.x * amountOfInitialConditions;
	numb* y = s + (blockDim.x + threadIdx.x) * amountOfInitialConditions;
	numb* z = s + (2 * blockDim.x + threadIdx.x) * amountOfInitialConditions;
	numb* localValues = s + (3 * blockDim.x * amountOfInitialConditions) + (threadIdx.x * amountOfValues);

	int idx = threadIdx.x + blockIdx.x * blockDim.x;

	size_t amountOfNTPoints = (size_t)ucuda_steps_per_block(NT, h);   // см. LLEKernelCUDA
	// The loop adds one more step after its iterations (see ucuda_steps_per_block),
	// so a block of amountOfNTPoints steps is amountOfNTPoints - 1 iterations.
	const size_t blockIters = amountOfNTPoints > 0 ? amountOfNTPoints - 1 : 0;

	if (idx >= nPtsLimiter)
		return;

	for (int i = 0; i < amountOfInitialConditions; ++i)
		x[i] = initialConditions[i];

	for (int i = 0; i < amountOfValues; ++i)
		localValues[i] = values[i];

	for (int i = 0; i < dimension; ++i)
		x[indicesOfMutVars[i]] = getValueByIdx(amountOfCalculatedPoints + idx,
			nPts, ranges[i * 2], ranges[i * 2 + 1], i);

	size_t seed = idx;
	curandState_t state;

	curand_init(seed, 0, 0, &state);

	numb zPower = 0;

	for (int i = 0; i < amountOfInitialConditions; ++i)
	{
		z[i] = 0;
	}

	for (int i = 0; i < amountOfInitialConditions; ++i)
	{
		curand_init(seed + i, 0, 0, &state);
		z[i] = curand_uniform(&state) - (numb)0.5;
		//z[i] = 0.5 * (sinf(idx * (i * idx + 1) + 1));	// 0.2171828 change to z[i] = rand(0, 1) - 0.5;
		zPower += z[i] * z[i];
	}

	zPower = sqrt(zPower);

	for (int i = 0; i < amountOfInitialConditions; i++)
	{
		z[i] /= zPower;
	}

	// Транзиент — ровно amountOfPointsForSkip шагов (цикл делает ещё шаг после итераций).
	if (amountOfPointsForSkip > 0)
		loopCalculateDiscreteModel_int(x, localValues, h, amountOfPointsForSkip - 1,
			amountOfInitialConditions, 1, 0, maxValue, nullptr, idx * sizeOfBlock);

	//Calculating

	for (int i = 0; i < amountOfInitialConditions; ++i) {
		y[i] = z[i] * eps + x[i];
	}

	numb result = 0;

	for (int i = 0; i < sizeOfBlock; ++i)
	{
		bool flag = loopCalculateDiscreteModel_int(x, localValues, h, blockIters,
			amountOfInitialConditions, 1, 0, maxValue, nullptr, idx * sizeOfBlock);
		if (!flag) { resultArray[idx] = nan(""); return; }

		flag = loopCalculateDiscreteModel_int(y, localValues, h, blockIters,
			amountOfInitialConditions, 1, 0, maxValue, nullptr, idx * sizeOfBlock);
		if (!flag) { resultArray[idx] = nan(""); return; }

		numb tempData = 0;
		numb tempData2 = 0;

		for (int l = 0; l < amountOfInitialConditions; ++l) {
			tempData2 = 1 / eps;
			tempData2 = tempData2 * (x[l] - y[l]);
			tempData += tempData2 * tempData2;
		}

		tempData = sqrt(tempData);

		//for (int l = 0; l < amountOfInitialConditions; ++l)
		//	tempData += (x[l] - y[l]) * (x[l] - y[l]);
		//tempData = sqrt(tempData) / eps;

		if (!(tempData > (numb)1e-300) || isinf(tempData)) {
			resultArray[idx] = nan("");
			return;
		}
		result += log(tempData);
		tempData = (1 / tempData);

		for (int j = 0; j < amountOfInitialConditions; ++j) {
			y[j] = (numb)(x[j] - ((x[j] - y[j]) * tempData));
		}
	}

	resultArray[idx] = result / ((numb)sizeOfBlock * (numb)amountOfNTPoints * h);
}
#endif

// projectionOperator + gramSchmidtProcess + LSKernelCUDA — выведены из
// NVRTC-гарда (нужны для LS). curand_kernel.h теперь доступен под NVRTC.
#endif // __CUDACC_RTC__  (закрытие гарда, открытого выше для LLE_IC)

//find projection operation (ab)
__device__ __host__ void projectionOperator(numb* a, numb* b, numb* minuend, int amountOfValues)
{
	numb numerator = 0;
	numb denominator = 0;
	for (int i = 0; i < amountOfValues; ++i)
	{
		numerator += a[i] * b[i];
		denominator += b[i] * b[i];
	}

	numb fraction = denominator == 0 ? 0 : numerator / denominator;

	for (int i = 0; i < amountOfValues; ++i)
		minuend[i] -= fraction * b[i];
}

__device__ __host__ void gramSchmidtProcess(numb* a, numb* b, int amountOfVectorsAndValuesInVector, numb* denominators=nullptr/*They are is equale for our task*/)
{
	for (int i = 0; i < amountOfVectorsAndValuesInVector; ++i)
	{
		for (int j = 0; j < amountOfVectorsAndValuesInVector; ++j)
			b[j + i * amountOfVectorsAndValuesInVector] = a[j + i * amountOfVectorsAndValuesInVector];

		for (int j = 0; j < i; ++j)
			projectionOperator(a + i * amountOfVectorsAndValuesInVector,
				b + j * amountOfVectorsAndValuesInVector,
				b + i * amountOfVectorsAndValuesInVector,
				amountOfVectorsAndValuesInVector);
	}

	for (int i = 0; i < amountOfVectorsAndValuesInVector; ++i)
	{
		numb denominator = 0;
		for (int j = 0; j < amountOfVectorsAndValuesInVector; ++j)
			denominator += b[i * amountOfVectorsAndValuesInVector + j] * b[i * amountOfVectorsAndValuesInVector + j];
		denominator = sqrt(denominator);
		for (int j = 0; j < amountOfVectorsAndValuesInVector; ++j)
			b[i * amountOfVectorsAndValuesInVector + j] = denominator == 0 ? 0 : b[i * amountOfVectorsAndValuesInVector + j] / denominator;

		if (denominators != nullptr)
			denominators[i] = denominator;
	}
}

#ifdef UCUDA_LYAP_NX
// gramSchmidtProcess для ДАУ: K = UCUDA_LYAP_NX векторов длины n (шаг n), всё — по первым
// K компонентам (x); z-часть результата обнуляется, и клон x + eps*b стартует с z траектории
// (это только предиктор Ньютона: метод ДАУ решает связь заново). Нести z-часть линейной
// комбинацией нельзя: при близких показателях (λ1 ≈ λ2) x-часть вектора после вычитания
// мала, нелинейный остаток z-части делится на неё, и предиктор уходит (Mikhailov DAU_n:
// vd клона -4.6 при -0.44 у траектории, sinh(vd/NVT) ~ 1e42, точка помечалась ушедшей).
__device__ __host__ void ucudaGramSchmidtDae(numb* a, numb* b, int n, numb* denominators = nullptr)
{
	constexpr int K = UCUDA_LYAP_NX;
	for (int i = 0; i < K; ++i)
	{
		for (int j = 0; j < K; ++j)
			b[i * n + j] = a[i * n + j];
		for (int j = K; j < n; ++j)
			b[i * n + j] = 0;

		for (int j = 0; j < i; ++j)
		{
			numb numerator = 0, denominator = 0;
			for (int k = 0; k < K; ++k)
			{
				numerator += a[i * n + k] * b[j * n + k];
				denominator += b[j * n + k] * b[j * n + k];
			}
			numb fraction = denominator == 0 ? 0 : numerator / denominator;
			for (int k = 0; k < K; ++k)
				b[i * n + k] -= fraction * b[j * n + k];
		}
	}

	for (int i = 0; i < K; ++i)
	{
		numb denominator = 0;
		for (int j = 0; j < K; ++j)
			denominator += b[i * n + j] * b[i * n + j];
		denominator = sqrt(denominator);
		for (int j = 0; j < K; ++j)
			b[i * n + j] = denominator == 0 ? 0 : b[i * n + j] / denominator;

		if (denominators != nullptr)
			denominators[i] = denominator;
	}
}
#endif

// error_estim 7 — показатель сжатия ошибки за один цикл вперёд-назад,
// посчитанный схемой Беннеттина поверх ТОГО ЖЕ forward-backward оператора,
// что и оценщики 4..6. Возвращает log10 ρ за цикл, где ρ — спектральный
// радиус оператора цикла; это ровно та величина, которую даёт линеаризованный
// расчёт через матрицу монодромии (Phi_b*Phi_f) и max|eig|.
//
// Зачем отдельная схема, если 6 тоже делит на число циклов: там мерится
// усиление ОДНОГО вектора, которое зависит от его направления (при малом числе
// циклов карта идёт крапом) и упирается либо в нелинейное насыщение при ρ>1,
// либо в машинный ноль при ρ<1. Здесь возмущение ренормируется на eps после
// КАЖДОГО цикла, так что расчёт всё время идёт в линейном режиме, а базис
// ортонормируется — направление сходится к доминирующему за пару циклов.
//
// Опорная орбита — мастер (вдоль неё и линеаризуют), клоны — AMOUNTOFX слейвов,
// стартующих из Xm(t0) + eps*e_k и подтягиваемых к мастеру теми же K, что и
// обычный слейв. Якобиан не нужен: это та же клон-схема, что в LSKernelCUDA.
//
// denominators[] после GS несут весь спектр |λ_k| оператора цикла; наружу
// отдаём только ведущий (denominators[0]) — если понадобится остальной спектр,
// он тут уже посчитан.
//
// ТОЛЬКО unidirectional: при bidir мастер сам подтягивается к слейву, оператор
// действует на совместном состоянии (2N измерений), и ρ означала бы уже не то,
// что считает линеаризация вдоль свободной мастер-орбиты. Вызывающий код в этом
// случае сюда не заходит.
__device__ numb fsBenettinCycleExponent(
	const numb* masterWindow,
	const numb* values,
	const numb h,
	const int amountOfIterations,
	const int amountOfX,
	const numb maxValue,
	const int iterOfSynchr,
	const numb* kForward,
	const numb* kBackward,
	const numb eps,
	const int gsWarmup)
{
	if (!(eps > 0) || iterOfSynchr <= 0)
		return fsDivergedError();

	// Прогревочные циклы: их логарифмы в среднее не идут. Стартовый базис с
	// доминирующим направлением не совпадает, и первые циклы дают
	// нерепрезентативные коэффициенты; в среднем по ВСЕМ циклам это смещение
	// вымывается лишь как O(1/m), из-за чего сходимость требовала сотни циклов.
	// Отбросив разогрев, получаем сходимость по |λ2/λ1|^m — ориентация базиса
	// сходится геометрически, и вымывать из среднего уже нечего.
	// Клампим, а не отбраковываем: хотя бы один цикл обязан попасть в среднее.
	const int warmup = (gsWarmup <= 0) ? 0
		: ((gsWarmup >= iterOfSynchr) ? iterOfSynchr - 1 : gsWarmup);

	numb y[AMOUNTOFX * AMOUNTOFX];   // клоны в абсолютных координатах
	numb z[AMOUNTOFX * AMOUNTOFX];   // ортонормированный базис после GS
	numb denominators[AMOUNTOFX];
	numb Xm[AMOUNTOFX];
	numb K_local[FS_KLEN];
	FsPid pidC[AMOUNTOFX];   // ПИД-состояние каждого клона (при FS_pid)

	// Стартовый базис — единичный, а не случайный (как в LS): направления тогда
	// детерминированы, ячейка воспроизводится бит-в-бит и seed не нужен. За
	// первые же циклы GS всё равно развернёт базис под оператор.
	for (int k = 0; k < amountOfX; ++k)
		for (int j = 0; j < amountOfX; ++j)
			y[k * amountOfX + j] = masterWindow[j] + ((k == j) ? eps : (numb)0);

	numb sumLog10 = 0;
	int  counted = 0;

	for (int m = 0; m < iterOfSynchr; ++m) {

		fsLoadGains(K_local, kForward, amountOfX);
		if (FS_PID_ON) for (int k = 0; k < amountOfX; ++k) fsPidReset(pidC[k]);
		for (int i = 0; i < amountOfIterations - 1; ++i) {
			for (int j = 0; j < amountOfX; ++j)
				Xm[j] = masterWindow[i * amountOfX + j];
			for (int k = 0; k < amountOfX; ++k)
				fsCouple(y + k * amountOfX, Xm, K_local, values, h, 1, pidC[k]);
		}

		fsLoadGains(K_local, kBackward, amountOfX);
		if (FS_PID_ON) for (int k = 0; k < amountOfX; ++k) fsPidReset(pidC[k]);
		for (int i = amountOfIterations - 1; i > 0; --i) {
			for (int j = 0; j < amountOfX; ++j)
				Xm[j] = masterWindow[i * amountOfX + j];
			for (int k = 0; k < amountOfX; ++k)
				fsCouple(y + k * amountOfX, Xm, K_local, values, h, 0, pidC[k]);
		}

		// Разлёт проверяем раз в цикл, а не на каждом шаге: ренормировка держит
		// клоны в eps-окрестности мастера, так что вылет за maxValue возможен
		// только при уже испорченном окне.
		for (int k = 0; k < amountOfX; ++k)
			if (fsStateDiverged(y + k * amountOfX, amountOfX, maxValue))
				return fsDivergedError();

		// Отклонения от мастера в стартовой точке окна — цикл вернул клоны
		// именно туда (последний проход обратный).
		for (int k = 0; k < amountOfX; ++k)
			for (int j = 0; j < amountOfX; ++j)
				y[k * amountOfX + j] -= masterWindow[j];

		gramSchmidtProcess(y, z, amountOfX, denominators);

		if (!(denominators[0] > 0))
			return fsDivergedError();
		if (m >= warmup) {
			sumLog10 += log10(denominators[0] / eps);
			++counted;
		}

		for (int k = 0; k < amountOfX; ++k)
			for (int j = 0; j < amountOfX; ++j)
				y[k * amountOfX + j] = masterWindow[j] + z[k * amountOfX + j] * eps;
	}

	return sumLog10 / (numb)counted;
}

// Грам-Шмидт NT-блока LS для N = AMOUNTOFX: та же арифметика, что gramSchmidtProcess +
// projectionOperator (тот же порядок сумм, деление, а не умножение на обратное) — результат
// бит-в-бит, но размер известен компилятору: циклы развёрнуты, базис в регистрах, а не в
// shared. Во float при коротком NT это заметно (LS 2D 256², Эйлер, NT = 0.01: 257 -> 171 мс);
// в double блок упирается в FP64-деления, sqrt и log, и выигрыша нет.
__device__ __forceinline__ void ucudaGramSchmidtN(const numb* __restrict__ a, numb* __restrict__ b, numb* __restrict__ den)
{
	constexpr int N = AMOUNTOFX;
	numb B[N][N];
	#pragma unroll
	for (int i = 0; i < N; ++i) {
		#pragma unroll
		for (int j = 0; j < N; ++j) B[i][j] = a[i * N + j];
		#pragma unroll
		for (int jj = 0; jj < i; ++jj) {
			numb numerator = 0, denominator = 0;
			#pragma unroll
			for (int k = 0; k < N; ++k) {
				numerator += a[i * N + k] * B[jj][k];
				denominator += B[jj][k] * B[jj][k];
			}
			numb fraction = denominator == 0 ? 0 : numerator / denominator;
			#pragma unroll
			for (int k = 0; k < N; ++k) B[i][k] -= fraction * B[jj][k];
		}
	}
	#pragma unroll
	for (int i = 0; i < N; ++i) {
		numb denominator = 0;
		#pragma unroll
		for (int j = 0; j < N; ++j) denominator += B[i][j] * B[i][j];
		denominator = sqrt(denominator);
		#pragma unroll
		for (int j = 0; j < N; ++j) b[i * N + j] = denominator == 0 ? 0 : B[i][j] / denominator;
		den[i] = denominator;
	}
}

#if !defined(UCUDA_PRUNE_KERNELS) || defined(UCUDA_KEEP_LSKernelCUDA)
#ifdef UCUDA_LYAPCLASS
__global__ void LyapClassCUDA(
#else
__global__ void LSKernelCUDA(
#endif
	const int nPts,
	const int nPtsLimiter,
	const numb NT,
	const numb tMax,
	const int sizeOfBlock,
	const int amountOfCalculatedPoints,
	const size_t amountOfPointsForSkip,
	const int dimension,
	numb* ranges,
	const numb h,
	const numb eps,
	int* indicesOfMutVars,
	numb* initialConditions,
	const int amountOfInitialConditions,
	const numb* values,
	const int amountOfValues,
	const int amountOfIterations,
	const int preScaller,
	const int writableVar,
	const numb maxValue,
	numb* resultArray,
	const int hSweepAxis,
	const numb transientTime,
	const int logAxisMask,
	const volatile int* cancelFlag,
	int* progressCounter,
	const int progressStride,
	const numb vectorTransient
#ifdef UCUDA_LYAPCLASS
    , int lcWindow, int lcBurn, numb lcAngle, int lcPoint, int lcMap
#endif
    )
{
	extern __shared__ numb s[];

	unsigned long long buferForMem = 0;
	numb* x = s + threadIdx.x * amountOfInitialConditions;

	buferForMem += blockDim.x * amountOfInitialConditions;
	numb* y = s + buferForMem + amountOfInitialConditions * amountOfInitialConditions * threadIdx.x;

	buferForMem += blockDim.x * amountOfInitialConditions * amountOfInitialConditions;
	numb* z = s + buferForMem + amountOfInitialConditions * amountOfInitialConditions * threadIdx.x;

	buferForMem += blockDim.x * amountOfInitialConditions * amountOfInitialConditions;
	numb* localValues = s + buferForMem + amountOfValues * threadIdx.x;

	buferForMem += blockDim.x * amountOfValues;
	numb* result = s + buferForMem + amountOfInitialConditions * threadIdx.x;

	buferForMem += blockDim.x * amountOfInitialConditions;
	numb* denominators = s + buferForMem + amountOfInitialConditions * threadIdx.x;

	int idx = threadIdx.x + blockIdx.x * blockDim.x;

	if (idx >= nPtsLimiter)
		return;

	// Per-thread h override for a dt-sweep axis; falls back to the uniform
	// launch-wide h otherwise (identical to the pre-dt-sweep behaviour).
	numb h_local = h;
	if (hSweepAxis == 0)
		h_local = ((logAxisMask >> 0) & 1) ? getValueByIdx_log(amountOfCalculatedPoints + idx, nPts, ranges[0], ranges[1], 0)
		                                    : getValueByIdx(amountOfCalculatedPoints + idx, nPts, ranges[0], ranges[1], 0);
	else if (hSweepAxis == 1)
		h_local = ((logAxisMask >> 1) & 1) ? getValueByIdx_log(amountOfCalculatedPoints + idx, nPts, ranges[2], ranges[3], 1)
		                                    : getValueByIdx(amountOfCalculatedPoints + idx, nPts, ranges[2], ranges[3], 1);

	// See LLEKernelCUDA above for the tMax/NT vs NT/h reasoning.
	size_t amountOfNTPoints = (size_t)ucuda_steps_per_block(NT, h_local);

	// Degenerate/zero step -- see LLEKernelCUDA above. LS writes N doubles/thread.
	if (h_local <= 0 || amountOfNTPoints == 0) {
		for (int m = 0; m < amountOfInitialConditions; ++m) resultArray[idx * amountOfInitialConditions + m] = nan("");
		return;
	}
	// The loop adds one more step after its iterations (see ucuda_steps_per_block),
	// so a block of amountOfNTPoints steps is amountOfNTPoints - 1 iterations.
	const size_t blockIters = amountOfNTPoints > 0 ? amountOfNTPoints - 1 : 0;

	// Транзиент — ровно round(transientTime / h) шагов, как блоки (ucuda_steps_per_block), в свипе
	// по h и без него одинаково. loopCalculateDiscreteModel_int делает после цикла ещё шаг, поэтому
	// ниже он зовётся с amountOfPointsForSkip_local - 1 итерациями; раньше транзиент шёл на шаг
	// дольше заданного, и клоны стартовали в другой фазе, чем у адаптивного шага (T0 ровно).
	(void)amountOfPointsForSkip;
	// Транзиент касательных векторов: первые warmBlocks блоков клоны перенормируются, но их
	// растяжение в сумму не идёт — пока рамка выравнивается, в ней копится ln(1/c) от
	// случайного начального направления, и показатель зависел бы от него как ~ln(1/c)/tMax.
	const int warmBlocks = vectorTransient > 0 ? (int)ucuda_steps_per_block(vectorTransient, NT) : 0;
	size_t amountOfPointsForSkip_local = (size_t)ucuda_steps_per_block(transientTime, h_local);

	for (int i = 0; i < amountOfInitialConditions; ++i)
	{
		x[i] = initialConditions[i];
		result[i] = 0;
		denominators[i] = 0;
	}

	for (int i = 0; i < amountOfValues; ++i)
		localValues[i] = values[i];

	if (par_or_var == 1) {
		for (int i = 0; i < dimension; ++i) {
			if (i == hSweepAxis) continue;
			bool isLog = (logAxisMask >> i) & 1;
			localValues[indicesOfMutVars[i]] = isLog ? getValueByIdx_log(amountOfCalculatedPoints + idx, nPts, ranges[i * 2], ranges[i * 2 + 1], i)
			                                          : getValueByIdx(amountOfCalculatedPoints + idx, nPts, ranges[i * 2], ranges[i * 2 + 1], i);
		}
	}
	else if (par_or_var == 0) {
		for (int i = 0; i < dimension; ++i) {
			if (i == hSweepAxis) continue;
			bool isLog = (logAxisMask >> i) & 1;
			x[indicesOfMutVars[i]] = isLog ? getValueByIdx_log(amountOfCalculatedPoints + idx, nPts, ranges[i * 2], ranges[i * 2 + 1], i)
			                                : getValueByIdx(amountOfCalculatedPoints + idx, nPts, ranges[i * 2], ranges[i * 2 + 1], i);
		}
	}
	else if (par_or_var == 2) {
			// Host never combines mixed param/IC (par_or_var==2) with an h-axis in
			// the same request (see run_ls_2d) -- this branch is unaffected.
			x[indicesOfMutVars[0]]			  = ((logAxisMask >> 0) & 1) ? getValueByIdx_log(amountOfCalculatedPoints + idx, nPts, ranges[0], ranges[1], 0)
			                                                              : getValueByIdx(amountOfCalculatedPoints + idx, nPts, ranges[0], ranges[1], 0);
			localValues[indicesOfMutVars[1]] = ((logAxisMask >> 1) & 1) ? getValueByIdx_log(amountOfCalculatedPoints + idx, nPts, ranges[2], ranges[3], 1)
			                                                              : getValueByIdx(amountOfCalculatedPoints + idx, nPts, ranges[2], ranges[3], 1);
	}
#ifdef UCUDA_LYAP_NX
	calculateDiscreteModel(x, UCUDA_TA((numb)0) localValues, (numb)0);   // ДАУ: z0 на связь при параметрах точки
#endif

	// Общий seed для всех потоков + номер подпоследовательности = глобальный индекс точки (см.
	// LLEKernelCUDA выше — тот же аргумент против idx-как-seed).
	const unsigned long long ppSeed = 1234567891ULL;
	curandState_t state;

	curand_init(ppSeed, (unsigned long long)amountOfCalculatedPoints + idx, 0, &state);

	for (int j = 0; j < UCUDA_LYAP_K(amountOfInitialConditions); ++j)
	{
		numb zPower = 0;
		for (int i = 0; i < UCUDA_LYAP_K(amountOfInitialConditions); ++i)
		{
			z[j * amountOfInitialConditions + i] = curand_uniform(&state) - (numb)0.5;
			zPower += z[j * amountOfInitialConditions + i] * z[j * amountOfInitialConditions + i];
		}
#ifdef UCUDA_LYAP_NX
		for (int i = UCUDA_LYAP_NX; i < amountOfInitialConditions; ++i)
			z[j * amountOfInitialConditions + i] = 0;
#endif

		zPower = sqrt(zPower);

		for (int i = 0; i < amountOfInitialConditions; i++)
		{
			z[j * amountOfInitialConditions + i] /= zPower;
		}
	}

	// Тики — только по ведущей траектории (как в LLEKernelCUDA): N копий
	// делают столько же шагов каждая, и счёт по ним раздул бы ожидаемый итог.
	int ticks = 0;
	const size_t totalSteps = amountOfPointsForSkip_local + (size_t)(sizeOfBlock + warmBlocks) * amountOfNTPoints;

	UCUDA_NVAR(ucudaStep, 0)   // номер шага основной траектории; клоны начинают блок с ним же
	int flag = amountOfPointsForSkip_local == 0 ? 1
		: loopCalculateDiscreteModel_int(x, localValues, h_local, amountOfPointsForSkip_local - 1, amountOfInitialConditions, 1, 0, maxValue, nullptr, idx * sizeOfBlock,
		1, cancelFlag, progressCounter, progressStride, &ticks UCUDA_NA(&ucudaStep));

	if (flag == 0 || flag == REGIME_CANCELLED) {
		for (int m = 0; m < amountOfInitialConditions; ++m) resultArray[idx * amountOfInitialConditions + m] = ucudaNoDataValue(flag);
		ucudaProgressTopUp(progressCounter, progressStride, totalSteps, ticks);
		return;
	}

	//Calculating

#ifdef UCUDA_LYAP_NX
	ucudaGramSchmidtDae(z, y, amountOfInitialConditions);
#else
	gramSchmidtProcess(z, y, amountOfInitialConditions);
#endif

	for (int j = 0; j < UCUDA_LYAP_K(amountOfInitialConditions); ++j)
	{
		for (int i = 0; i < amountOfInitialConditions; ++i) {
			y[j * amountOfInitialConditions + i] = y[j * amountOfInitialConditions + i] * eps + x[i];
		}
#ifdef UCUDA_LYAP_NX
		ucudaDaeProject(y + j * amountOfInitialConditions, x, UCUDA_TA((numb)ucudaStep * h_local) localValues, amountOfInitialConditions);
#endif
	}

	//numb result = 0;
	size_t sinceTick = 0, sinceCancel = 0;   // прогресс и Stop по NT-блокам — см. ucudaBlockSignals

#ifdef UCUDA_LYAPCLASS
    lyapclass::Window<AMOUNTOFX> lc;
    lc.init(resultArray + (size_t)nPtsLimiter*AMOUNTOFX, idx, nPtsLimiter,
            lcWindow, lcBurn, lcAngle, lcPoint != 0);
#endif
    for (int i = 0; i < warmBlocks + sizeOfBlock; ++i)
	{
		UCUDA_NVAR(ucudaBlock0, ucudaStep)   // клоны идут блок с того же момента, что и x
		flag = loopCalculateDiscreteModel_int(x, localValues, h_local, blockIters, amountOfInitialConditions, 1, 0, maxValue, nullptr, idx * sizeOfBlock,
			1, nullptr, nullptr, 0, nullptr UCUDA_NA(&ucudaStep));
		if (flag != 0 && ucudaBlockSignals(cancelFlag, progressCounter, progressStride, amountOfNTPoints, sinceTick, sinceCancel, ticks))
			flag = REGIME_CANCELLED;
		if (flag == 0 || flag == REGIME_CANCELLED) {
			for (int m = 0; m < amountOfInitialConditions; ++m) resultArray[idx * amountOfInitialConditions + m] = ucudaNoDataValue(flag);
			ucudaProgressTopUp(progressCounter, progressStride, totalSteps, ticks);
#ifdef UCUDA_LYAPCLASS
			lc.flush();
#endif
			return;
		}
		for (int j = 0; j < UCUDA_LYAP_K(amountOfInitialConditions); ++j)
		{
			UCUDA_NVAR(ucudaClone, ucudaBlock0)
			flag = loopCalculateDiscreteModel_int(y + j * amountOfInitialConditions, localValues, h_local, blockIters, amountOfInitialConditions, 1, 0, maxValue, nullptr, idx * sizeOfBlock,
				1, nullptr, nullptr, 0, nullptr UCUDA_NA(&ucudaClone));
			if (flag == 0 || flag == REGIME_CANCELLED) {
				for (int m = 0; m < amountOfInitialConditions; ++m) resultArray[idx * amountOfInitialConditions + m] = ucudaNoDataValue(flag);
				ucudaProgressTopUp(progressCounter, progressStride, totalSteps, ticks);
#ifdef UCUDA_LYAPCLASS
				lc.flush();
#endif
				return;
			}
		}

		//I'M STOPPED HERE!!!!!!!!!!!!

		//__syncthreads();

		//NORMALIZTION??????????
		for (int k = 0; k < UCUDA_LYAP_K(amountOfInitialConditions); ++k)
			for (int l = 0; l < amountOfInitialConditions; ++l)
				y[k * amountOfInitialConditions + l] = y[k * amountOfInitialConditions + l] - x[l];

#ifdef UCUDA_LYAP_NX
		ucudaGramSchmidtDae(y, z, amountOfInitialConditions, denominators);
#else
		// Развёрнутый вариант — до 8 переменных: дальше базис N² не помещается в регистры.
		if (AMOUNTOFX <= 8 && amountOfInitialConditions == AMOUNTOFX) ucudaGramSchmidtN(y, z, denominators);
		else gramSchmidtProcess(y, z, amountOfInitialConditions, denominators);
#endif
		for (int k = 0; k < UCUDA_LYAP_K(amountOfInitialConditions); ++k) {
			if (!(denominators[k] > 0) || isinf(denominators[k])) {
				for (int m = 0; m < amountOfInitialConditions; ++m)
					resultArray[idx * amountOfInitialConditions + m] = nan("");
				ucudaProgressTopUp(progressCounter, progressStride, totalSteps, ticks);
#ifdef UCUDA_LYAPCLASS
				lc.flush();
#endif
				return;
			}
		}
#ifdef UCUDA_LYAPCLASS
        if (i >= warmBlocks && i-warmBlocks < sizeOfBlock-lcBurn)
            lc.sample_speed(i-warmBlocks, x, UCUDA_TA((numb)ucudaStep*h_local)
                            localValues, h_local, lcMap != 0);
        // One log per exponent serves both the window and the LS sum below.
        numb logd[AMOUNTOFX];
        for (int k = 0; k < AMOUNTOFX; ++k) logd[k] = log(denominators[k] / eps);
        // A CLV breakdown only drops the classification: the spectrum below is unaffected.
        if (i >= warmBlocks && lc.stats[lyapclass::failed] == 0
            && !lc.push(i-warmBlocks, sizeOfBlock, x, y, z, denominators, logd, eps,
                        (numb)amountOfNTPoints * h_local, cancelFlag)) {
            if (cancelFlag && *cancelFlag) {
                for (int j=0; j<AMOUNTOFX; ++j) resultArray[idx*AMOUNTOFX+j] = ucudaNoDataValue(REGIME_CANCELLED);
                ucudaProgressTopUp(progressCounter, progressStride, totalSteps, ticks);
                lc.flush();
                return;
            }
            lc.stats[lyapclass::failed] = 1;
        }
#endif

		//denominator[amountOfInitialConditions];

		for (int k = 0; k < UCUDA_LYAP_K(amountOfInitialConditions); ++k)
		{
#ifdef UCUDA_LYAPCLASS
			if (i >= warmBlocks) result[k] += logd[k];
#else
			if (i >= warmBlocks) result[k] += log(denominators[k] / eps);
#endif

			for (int j = 0; j < amountOfInitialConditions; ++j) {
				y[k * amountOfInitialConditions + j] = (numb)(x[j] + z[k * amountOfInitialConditions + j] * eps);
			}
#ifdef UCUDA_LYAP_NX
			ucudaDaeProject(y + k * amountOfInitialConditions, x, UCUDA_TA((numb)ucudaStep * h_local) localValues, amountOfInitialConditions);
#endif
		}
	}

	const numb tIntegrated = (numb)sizeOfBlock * (numb)amountOfNTPoints * h_local;
	for (int i = 0; i < UCUDA_LYAP_K(amountOfInitialConditions); ++i)
		resultArray[idx * amountOfInitialConditions + i] = result[i] / tIntegrated;
#ifdef UCUDA_LYAPCLASS
	lc.flush();
#endif
#ifdef UCUDA_LYAP_NX
	for (int i = UCUDA_LYAP_NX; i < amountOfInitialConditions; ++i)   // хост обрезает спектр до x
		resultArray[idx * amountOfInitialConditions + i] = nan("");
#endif
	ucudaProgressTopUp(progressCounter, progressStride, totalSteps, ticks);
}
#endif

// Всё что ниже снова под гардом — engine не зовёт, потенциально хост-only.
#ifndef __CUDACC_RTC__

#if !defined(UCUDA_PRUNE_KERNELS) || defined(UCUDA_KEEP_LSKernelICCUDA)
__global__ void LSKernelICCUDA(
	const int nPts,
	const int nPtsLimiter,
	const numb NT,
	const numb tMax,
	const int sizeOfBlock,
	const int amountOfCalculatedPoints,
	const size_t amountOfPointsForSkip,
	const int dimension,
	numb* ranges,
	const numb h,
	const numb eps,
	int* indicesOfMutVars,
	numb* initialConditions,
	const int amountOfInitialConditions,
	const numb* values,
	const int amountOfValues,
	const int amountOfIterations,
	const int preScaller,
	const int writableVar,
	const numb maxValue,
	numb* resultArray)
{
	extern __shared__ numb s[];

	unsigned long long buferForMem = 0;
	numb* x = s + threadIdx.x * amountOfInitialConditions;

	buferForMem += blockDim.x * amountOfInitialConditions;
	numb* y = s + buferForMem + amountOfInitialConditions * amountOfInitialConditions * threadIdx.x;

	buferForMem += blockDim.x * amountOfInitialConditions * amountOfInitialConditions;
	numb* z = s + buferForMem + amountOfInitialConditions * amountOfInitialConditions * threadIdx.x;

	buferForMem += blockDim.x * amountOfInitialConditions * amountOfInitialConditions;
	numb* localValues = s + buferForMem + amountOfValues * threadIdx.x;

	buferForMem += blockDim.x * amountOfValues;
	numb* result = s + buferForMem + amountOfInitialConditions * threadIdx.x;

	buferForMem += blockDim.x * amountOfInitialConditions;
	numb* denominators = s + buferForMem + amountOfInitialConditions * threadIdx.x;

	int idx = threadIdx.x + blockIdx.x * blockDim.x;

	size_t amountOfNTPoints = (size_t)ucuda_steps_per_block(NT, h);   // см. LLEKernelCUDA
	// The loop adds one more step after its iterations (see ucuda_steps_per_block),
	// so a block of amountOfNTPoints steps is amountOfNTPoints - 1 iterations.
	const size_t blockIters = amountOfNTPoints > 0 ? amountOfNTPoints - 1 : 0;

	if (idx >= nPtsLimiter)
		return;

	for (int i = 0; i < amountOfInitialConditions; ++i)
	{
		x[i] = initialConditions[i];
		result[i] = 0;
		denominators[i] = 0;
	}

	for (int i = 0; i < amountOfValues; ++i)
		localValues[i] = values[i];

	for (int i = 0; i < dimension; ++i)
		x[indicesOfMutVars[i]] = getValueByIdx(amountOfCalculatedPoints + idx,
			nPts, ranges[i * 2], ranges[i * 2 + 1], i);

	size_t seed = idx;
	curandState_t state;

	curand_init(seed, 0, 0, &state);

	for (int j = 0; j < amountOfInitialConditions; ++j)
	{
		numb zPower = 0;
		for (int i = 0; i < amountOfInitialConditions; ++i)
		{
			curand_init(seed + j * amountOfInitialConditions + i, 0, 0, &state);
			z[j * amountOfInitialConditions + i] = curand_uniform(&state) - (numb)0.5;
			//z[j * amountOfInitialConditions + i] = sinf(0.2171828 * (i + 1) * (j + 1) + idx + (0.2171828 + i * j * idx)) * 0.5;//0.5 * (sinf(idx * ((1 + i + j) * idx + 1) + 1));	// 0.2171828 change to z[i] = rand(0, 1) - 0.5;
			zPower += z[j * amountOfInitialConditions + i] * z[j * amountOfInitialConditions + i];
		}

		zPower = sqrt(zPower);

		for (int i = 0; i < amountOfInitialConditions; i++)
		{
			z[j * amountOfInitialConditions + i] /= zPower;
		}
	}

	// Транзиент — ровно amountOfPointsForSkip шагов (цикл делает ещё шаг после итераций).
	if (amountOfPointsForSkip > 0)
		loopCalculateDiscreteModel_int(x, localValues, h, amountOfPointsForSkip - 1,
			amountOfInitialConditions, 1, 0, maxValue, nullptr, idx * sizeOfBlock);

	//Calculating

	gramSchmidtProcess(z, y, amountOfInitialConditions);

	for (int j = 0; j < amountOfInitialConditions; ++j)
	{
		for (int i = 0; i < amountOfInitialConditions; ++i) {
			y[j * amountOfInitialConditions + i] = y[j * amountOfInitialConditions + i] * eps + x[i];
		}
	}

	//numb result = 0;

	for (int i = 0; i < sizeOfBlock; ++i)
	{
		bool flag = loopCalculateDiscreteModel_int(x, localValues, h, blockIters,
			amountOfInitialConditions, 1, 0, maxValue, nullptr, idx * sizeOfBlock);
		if (!flag) {
			for (int m = 0; m < amountOfInitialConditions; ++m)
				resultArray[idx * amountOfInitialConditions + m] = nan("");
			return;
		}

		for (int j = 0; j < amountOfInitialConditions; ++j)
		{
			flag = loopCalculateDiscreteModel_int(y + j * amountOfInitialConditions, localValues, h, blockIters,
				amountOfInitialConditions, 1, 0, maxValue, nullptr, idx * sizeOfBlock);
			if (!flag) {
				for (int m = 0; m < amountOfInitialConditions; ++m)
					resultArray[idx * amountOfInitialConditions + m] = nan("");
				return;
			}
		}

		//I'M STOPPED HERE!!!!!!!!!!!!

		//__syncthreads();

		//NORMALIZTION??????????
		for (int k = 0; k < amountOfInitialConditions; ++k)
			for (int l = 0; l < amountOfInitialConditions; ++l)
				y[k * amountOfInitialConditions + l] = y[k * amountOfInitialConditions + l] - x[l];

		gramSchmidtProcess(y, z, amountOfInitialConditions, denominators);

		//denominator[amountOfInitialConditions];

		for (int k = 0; k < amountOfInitialConditions; ++k)
		{
			if (!(denominators[k] > 0) || isinf(denominators[k])) {
				for (int m = 0; m < amountOfInitialConditions; ++m)
					resultArray[idx * amountOfInitialConditions + m] = nan("");
				return;
			}
			result[k] += log(denominators[k] / eps);

			for (int j = 0; j < amountOfInitialConditions; ++j) {
				y[k * amountOfInitialConditions + j] = (numb)(x[j] + z[k * amountOfInitialConditions + j] * eps);
			}
		}
	}

	const numb tIntegrated = (numb)sizeOfBlock * (numb)amountOfNTPoints * h;
	for (int i = 0; i < amountOfInitialConditions; ++i)
		resultArray[idx * amountOfInitialConditions + i] = result[i] / tIntegrated;
}
#endif

// Нахождение среднего значения пиков и межпиковых интервалов

#if !defined(UCUDA_PRUNE_KERNELS) || defined(UCUDA_KEEP_avgPeakFinderCUDA_logMaximas)
__global__ void avgPeakFinderCUDA_logMaximas(numb* data, const int sizeOfBlock, const int amountOfBlocks,
	numb* outAvgPeaks, numb* AvgTimeOfPeaks, numb* outPeaks, numb* timeOfPeaks, int* systemCheker, numb h)
{
	// Вычисляем индекс потока, в котором находимся в даный момент
	int idx = threadIdx.x + blockIdx.x * blockDim.x;
	if (idx >= amountOfBlocks)		// Если существует поток с большим индексом, чем требуется - сразу завершаем его
		return;

	// systemCheker — REGIME_* из configCUDA.h (1 = Osc, -1 = FP, 0 = Unbound).
	if (systemCheker[idx] == REGIME_UNBOUND)
	{
		outAvgPeaks[idx] = 999;
		AvgTimeOfPeaks[idx] = 999;
		return;
	}

	if (systemCheker[idx] == REGIME_FIXED_POINT)
	{
		outAvgPeaks[idx] = data[idx * sizeOfBlock + sizeOfBlock-1];
		AvgTimeOfPeaks[idx] = -1.0;
		return;
	}

	outAvgPeaks[idx] = 0;
	AvgTimeOfPeaks[idx] = 0;

	int amountOfPeaks = peakFinder(data, idx * sizeOfBlock, sizeOfBlock, outPeaks, timeOfPeaks, h);

	if (amountOfPeaks <= 0) //No peaks
	{
		outAvgPeaks[idx] = -999;
		AvgTimeOfPeaks[idx] = -1.0;
		return;
	}

	for (int i = 0; i < amountOfPeaks; ++i)
	{
		outAvgPeaks[idx] += (outPeaks[idx * sizeOfBlock + i]);
		AvgTimeOfPeaks[idx] += timeOfPeaks[idx * sizeOfBlock + i];
	}

	AvgTimeOfPeaks[idx] = AvgTimeOfPeaks[idx] * mult_interval;
	outAvgPeaks[idx] = outAvgPeaks[idx] * mult_peak;

	AvgTimeOfPeaks[idx] /= amountOfPeaks;

	if (outAvgPeaks[idx] > 0)
		outAvgPeaks[idx] = log10(outAvgPeaks[idx] / amountOfPeaks);
	else if (outAvgPeaks[idx] < 0)
		outAvgPeaks[idx] = -log10(abs(outAvgPeaks[idx]) / amountOfPeaks);
	else
		outAvgPeaks[idx] = 0;

	return;
}
#endif

// Открываем доступ под NVRTC для basins-pipeline (U-CUDA)
// Группа kernel'ов до CUDA_dbscan_search_unbound_points_kernel включительно
// нужна U-CUDA::run_basins. До правки весь блок был внутри
// `#ifndef __CUDACC_RTC__` (LLE/LS-зависимости), и NVRTC не находил символы
// в PTX (cuModuleGetFunction → "named symbol not found"). Здесь временно
// закрываем guard, оставляя последующие FastSynchro-kernels по-прежнему
// hidden под NVRTC (они тянут зависимости, NonLinAnal оставил их host-only).
#endif // __CUDACC_RTC__ — re-opened below after basins kernels

// Возвращает 4 флага: нужны ли (sum_p, sum_p², sum_i, sum_i²) для feat. Логика
// зеркалит compute_basin_feature: AVG→sum, RMS→sum², STDEV→оба. feature1/2 в
// kernel'е — uniform по warp'у, поэтому ветви компилируются в константы и
// dead code выпиливается.
__device__ __host__ __forceinline__
void feature_needs(int feat, bool& sp, bool& sp2, bool& si, bool& si2)
{
	sp = sp2 = si = si2 = false;
	switch (feat) {
		case BF_AVG_PEAKS:           case BF_LOG_AVG_PEAKS:
		case BF_SLOG_AVG_PEAKS:                                    sp  = true;             break;
		case BF_AVG_INTERVALS:       case BF_LOG_AVG_INTERVALS:    si  = true;             break;
		case BF_RMS_PEAKS:           case BF_LOG_RMS_PEAKS:        sp2 = true;             break;
		case BF_RMS_INTERVALS:       case BF_LOG_RMS_INTERVALS:    si2 = true;             break;
		case BF_STDEV_PEAKS:         case BF_LOG_STDEV_PEAKS:      sp  = true; sp2 = true; break;
		case BF_STDEV_INTERVALS:     case BF_LOG_STDEV_INTERVALS:  si  = true; si2 = true; break;
		default: break;
	}
}

// Финальный feature dispatch. mean_*/rms_*/std_* должны быть посчитаны, если
// feature_needs пометил соответствующий sum (иначе по контракту приходит 0,
// что для не-выбранной фичи всё равно никогда не используется).
__device__ __host__ __forceinline__
numb compute_basin_feature(int feat,
	numb mean_p, numb mean_i, numb rms_p, numb rms_i, numb std_p, numb std_i)
{
	switch (feat) {
		case BF_AVG_PEAKS:            return mean_p;
		case BF_AVG_INTERVALS:        return mean_i;
		case BF_RMS_PEAKS:            return rms_p;
		case BF_RMS_INTERVALS:        return rms_i;
		case BF_STDEV_PEAKS:          return std_p;
		case BF_STDEV_INTERVALS:      return std_i;
		case BF_LOG_AVG_PEAKS:        return mean_p == (numb)0 ? (numb)0 : (mean_p > 0 ?  log10(mean_p) : -log10(-mean_p));
		case BF_LOG_AVG_INTERVALS:    return mean_i == (numb)0 ? (numb)0 : (mean_i > 0 ?  log10(mean_i) : -log10(-mean_i));
		case BF_LOG_RMS_PEAKS:        return rms_p > 0 ? log10(rms_p) : (numb)-999;
		case BF_LOG_RMS_INTERVALS:    return rms_i > 0 ? log10(rms_i) : (numb)-999;
		case BF_LOG_STDEV_PEAKS:      return std_p > 0 ? log10(std_p) : (numb)-999;
		case BF_LOG_STDEV_INTERVALS:  return std_i > 0 ? log10(std_i) : (numb)-999;
		case BF_SLOG_AVG_PEAKS: {
			const numb a = mean_p < 0 ? -mean_p : mean_p;
			if (!(a > (numb)BF_SLOG_FLOOR)) return (numb)0;   // и NaN
			const numb v = log10(a / (numb)BF_SLOG_FLOOR);
			return mean_p < 0 ? -v : v;
		}
		default:                      return (numb)-999;
	}
}

// calculateDiscreteModelAvgPeaksCUDA -- calculateDiscreteModelCUDA fused with
// avgPeakFinderCUDA for basins of attraction. Same sweep point (shared
// ucudaSetupSweepPoint), same integrator, same REGIME_* semantics and the same
// sentinel values on the output.
//
// Basins asked for two buffers the length of the trajectory per cell (data and
// intervals) and returned two numbers from them. Every feature is a function of
// the running sums PeakStream already keeps, so neither buffer is needed: the
// cell integrates, accumulates, and writes its two features.
//
// hSweepAxis is fixed at -1: BasinsRequest has no h axis. logAxisMask carries
// only the ±log bits of the IC axes (UCUDA_SYMLOG_SHIFT + i); 0 is the linear
// grid the kernel always had.
#if !defined(UCUDA_PRUNE_KERNELS) || defined(UCUDA_KEEP_calculateDiscreteModelAvgPeaksCUDA)
__global__ void calculateDiscreteModelAvgPeaksCUDA(
	const int		nPts,
	const int		nPtsLimiter,
	const size_t	amountOfCalculatedPoints,
	const size_t	amountOfPointsForSkip,
	const int		dimension,
	numb* __restrict__			ranges,
	const numb		h,
	int* __restrict__			indicesOfMutVars,
	numb* __restrict__			initialConditions,
	const int		amountOfInitialConditions,
	const numb* __restrict__	values,
	const int		amountOfValues,
	const size_t	amountOfIterations,
	const int		preScaller,
	const int		writableVar,
	const numb		maxValue,
	numb*			outAvgPeaks,
	numb*			AvgTimeOfPeaks,
	int*			systemCheker,
	const bool		Par_or_Var,
	const numb		transientTime,
	const numb		tMax,
	const int		feature1,
	const int		feature2,
	const numb		mult1,
	const numb		mult2,
	const int		logAxisMask,
	const volatile int* cancelFlag,
	int*			progressCounter,
	const int		progressStride)
{
	extern __shared__ numb s[];
	const int sharedStride = ucuda_shared_stride(amountOfInitialConditions, amountOfValues);
	numb* localX = s + ( threadIdx.x * sharedStride );
	numb* localValues = localX + amountOfInitialConditions;

	int idx = threadIdx.x + blockIdx.x * blockDim.x;
	if (idx >= nPtsLimiter)
		return;

	int    ticks = 0;
	numb   h_local;
	size_t skip_local;
	size_t iters_local;
	if (!ucudaSetupSweepPoint(nPts, amountOfCalculatedPoints, idx, dimension, ranges, h,
			indicesOfMutVars, initialConditions, amountOfInitialConditions,
			values, amountOfValues, -1, logAxisMask,
			transientTime, tMax, preScaller,
			amountOfPointsForSkip, amountOfIterations,
			localX, localValues, h_local, skip_local, iters_local)) {
		if (systemCheker != nullptr) systemCheker[idx] = REGIME_UNBOUND;
		outAvgPeaks[idx]    = 999;
		AvgTimeOfPeaks[idx] = 999;
		if (progressCounter != nullptr && progressStride > 0)
			atomicAdd(progressCounter, (int)((amountOfPointsForSkip + amountOfIterations) / (size_t)progressStride));
		return;
	}

	UCUDA_NVAR(ucudaStep, 0)
	int flag = loopCalculateDiscreteModel_int(localX, localValues, h_local, skip_local,
		amountOfInitialConditions, preScaller, writableVar, maxValue, nullptr, 0, 1,
		cancelFlag, progressCounter, progressStride, &ticks UCUDA_NA(&ucudaStep));

	PeakStream peaks;
	peaks.init(nullptr, nullptr, 0, h * (numb)preScaller, iters_local, 0);

	if (flag == REGIME_OSCILLATION || flag == REGIME_FIXED_POINT)
		flag = loopCalculateDiscreteModelPeaks_int(localX, localValues, h_local, iters_local,
			amountOfInitialConditions, preScaller, writableVar, maxValue, peaks,
			cancelFlag, progressCounter, progressStride, &ticks UCUDA_NA(&ucudaStep));

	if (systemCheker != nullptr) systemCheker[idx] = flag;

	if (flag == REGIME_UNBOUND) {
		outAvgPeaks[idx]    = 999;
		AvgTimeOfPeaks[idx] = 999;
	}
	else if (flag == REGIME_FIXED_POINT) {
		// Батч-версия брала последний сэмпл траектории; стрим держит его в last.
		outAvgPeaks[idx]    = peaks.last;
		AvgTimeOfPeaks[idx] = -1.0;
	}
	else {
		const int amountOfPeaks = peaks.count();
		if (amountOfPeaks <= 0) {
			outAvgPeaks[idx]    = -999;
			AvgTimeOfPeaks[idx] = -1.0;
		}
		else {
			// Суммы копились в том же порядке, что и в батч-цикле, поэтому
			// результат совпадает побитово. feature_needs здесь не нужен:
			// считать все шесть статистик один раз на ячейку дешевле, чем
			// ветвиться, а неиспользуемые compute_basin_feature игнорирует.
			const numb inv_n  = (numb)1.0 / (numb)amountOfPeaks;
			const numb mean_p = peaks.sumP * inv_n;
			const numb mean_i = peaks.sumI * inv_n;
			const numb rms_p  = sqrt(peaks.sumP2 * inv_n);
			const numb rms_i  = sqrt(peaks.sumI2 * inv_n);
			const numb var_p  = peaks.sumP2 * inv_n - mean_p * mean_p;
			const numb var_i  = peaks.sumI2 * inv_n - mean_i * mean_i;
			const numb std_p  = sqrt(var_p < 0 ? (numb)0 : var_p);
			const numb std_i  = sqrt(var_i < 0 ? (numb)0 : var_i);

			outAvgPeaks[idx]    = mult1 * compute_basin_feature(feature1, mean_p, mean_i, rms_p, rms_i, std_p, std_i);
			AvgTimeOfPeaks[idx] = mult2 * compute_basin_feature(feature2, mean_p, mean_i, rms_p, rms_i, std_p, std_i);
		}
	}

	if (progressCounter != nullptr && progressStride > 0) {
		const size_t totalSteps = skip_local + iters_local;
		const int expected = (int)(totalSteps / (size_t)progressStride);
		if (expected > ticks) atomicAdd(progressCounter, expected - ticks);
	}
}
#endif

#if !defined(UCUDA_PRUNE_KERNELS) || defined(UCUDA_KEEP_avgPeakFinderCUDA)
__global__ void avgPeakFinderCUDA(numb* data, const int sizeOfBlock, const int amountOfBlocks,
	numb* outAvgPeaks, numb* AvgTimeOfPeaks, numb* outPeaks, numb* timeOfPeaks, int* systemCheker, numb h,
	int feature1, int feature2, numb mult1, numb mult2)
{
	int idx = threadIdx.x + blockIdx.x * blockDim.x;
	if (idx >= amountOfBlocks) return;

	// systemCheker — REGIME_* из configCUDA.h (1=Osc, -1=FP, 0=Unbound).
	// FP/Unbound — sentinel values, чтобы downstream DBSCAN их распознал;
	// фичи для них не считаем.
	if (systemCheker[idx] == REGIME_UNBOUND) {
		outAvgPeaks[idx]    = 999;
		AvgTimeOfPeaks[idx] = 999;
		return;
	}
	if (systemCheker[idx] == REGIME_FIXED_POINT) {
		outAvgPeaks[idx]    = data[idx * sizeOfBlock + sizeOfBlock - 1];
		AvgTimeOfPeaks[idx] = -1.0;
		return;
	}

	int amountOfPeaks = peakFinder(data, idx * sizeOfBlock, sizeOfBlock, outPeaks, timeOfPeaks, h);
	if (amountOfPeaks <= 0) {
		outAvgPeaks[idx]    = -999;
		AvgTimeOfPeaks[idx] = -1.0;
		return;
	}

	// Какие первичные суммы реально нужны для (feature1, feature2). feature1/2
	// одинаковы для всех threads в launch'е → branches uniform, компилятор
	// выкидывает мёртвые ветки. RAW значения (без mult) — масштаб применяем
	// только к финальной фиче в конце.
	bool a_sp, a_sp2, a_si, a_si2, b_sp, b_sp2, b_si, b_si2;
	feature_needs(feature1, a_sp, a_sp2, a_si, a_si2);
	feature_needs(feature2, b_sp, b_sp2, b_si, b_si2);
	const bool need_sp  = a_sp  || b_sp;
	const bool need_sp2 = a_sp2 || b_sp2;
	const bool need_si  = a_si  || b_si;
	const bool need_si2 = a_si2 || b_si2;

	numb sum_p = 0, sum_p2 = 0, sum_i = 0, sum_i2 = 0;
	for (int i = 0; i < amountOfPeaks; ++i) {
		if (need_sp || need_sp2) {
			numb p = outPeaks[idx * sizeOfBlock + i];
			if (need_sp)  sum_p  += p;
			if (need_sp2) sum_p2 += p * p;
		}
		if (need_si || need_si2) {
			numb it = timeOfPeaks[idx * sizeOfBlock + i];
			if (need_si)  sum_i  += it;
			if (need_si2) sum_i2 += it * it;
		}
	}

	numb inv_n = (numb)1.0 / (numb)amountOfPeaks;
	numb mean_p = need_sp  ? sum_p  * inv_n         : (numb)0;
	numb mean_i = need_si  ? sum_i  * inv_n         : (numb)0;
	numb rms_p  = need_sp2 ? sqrt(sum_p2 * inv_n)   : (numb)0;
	numb rms_i  = need_si2 ? sqrt(sum_i2 * inv_n)   : (numb)0;
	// var = E[x²] - E[x]²; floor at 0 чтобы sqrt не упал от округлений.
	numb std_p = 0;
	if (need_sp && need_sp2) {
		numb v = sum_p2 * inv_n - mean_p * mean_p;
		std_p = sqrt(v < 0 ? (numb)0 : v);
	}
	numb std_i = 0;
	if (need_si && need_si2) {
		numb v = sum_i2 * inv_n - mean_i * mean_i;
		std_i = sqrt(v < 0 ? (numb)0 : v);
	}

	outAvgPeaks[idx]    = mult1 * compute_basin_feature(feature1, mean_p, mean_i, rms_p, rms_i, std_p, std_i);
	AvgTimeOfPeaks[idx] = mult2 * compute_basin_feature(feature2, mean_p, mean_i, rms_p, rms_i, std_p, std_i);
}
#endif

#if !defined(UCUDA_PRUNE_KERNELS) || defined(UCUDA_KEEP_avgPeakFinderCUDA_for2Dbif)
__global__ void avgPeakFinderCUDA_for2Dbif(numb* data, const int sizeOfBlock, const int amountOfBlocks,
	numb* outAvgPeaks, numb* AvgTimeOfPeaks, numb* outPeaks, numb* timeOfPeaks, int* PeaksAmount, int* systemCheker, numb h)
{
	// Вычисляем индекс потока, в котором находимся в даный момент
	int idx = threadIdx.x + blockIdx.x * blockDim.x;
	if (idx >= amountOfBlocks)		// Если существует поток с большим индексом, чем требуется - сразу завершаем его
		return;

	// systemCheker — REGIME_* из configCUDA.h (1 = Osc, -1 = FP, 0 = Unbound).
	if (systemCheker[idx] == REGIME_UNBOUND)
	{
		outAvgPeaks[idx] = 999;
		AvgTimeOfPeaks[idx] = 999;
		PeaksAmount[idx] = 0;
		return;
	}

	if (systemCheker[idx] == REGIME_FIXED_POINT)
	{
		outAvgPeaks[idx] = data[idx * sizeOfBlock + sizeOfBlock - 1];
		AvgTimeOfPeaks[idx] = -1.0;
		PeaksAmount[idx] = 0;
		return;
	}

	outAvgPeaks[idx] = 0;
	AvgTimeOfPeaks[idx] = 0;

	int amountOfPeaks = peakFinder(data, idx * sizeOfBlock, sizeOfBlock, outPeaks, timeOfPeaks, h);

	if (amountOfPeaks <= 0)
	{
		outAvgPeaks[idx] = 1000;
		AvgTimeOfPeaks[idx] = 1000;
		PeaksAmount[idx] = 0;
		return;
	}

	for (int i = 0; i < amountOfPeaks; ++i)
	{
		outAvgPeaks[idx] += outPeaks[idx * sizeOfBlock + i];
		AvgTimeOfPeaks[idx] += timeOfPeaks[idx * sizeOfBlock + i];
	}
	PeaksAmount[idx] = amountOfPeaks;
	outAvgPeaks[idx] /= amountOfPeaks;
	AvgTimeOfPeaks[idx] /= amountOfPeaks;

	return;
}
#endif

// Seed-поиск (search_fixed / search_clear / search_unbound ниже) находит
// ЛЮБУЮ ещё не размеченную точку нужного типа, чтобы начать от неё новый
// кластер. Раньше все подходящие потоки писали `*res = idx` голой записью
// без атомарности — какой именно idx "победит", зависело от порядка
// завершения warp'ов/блоков и мог отличаться между запусками на одних и тех
// же данных. Из-за этого DBSCAN каждый прогон стартовал кластеры в разном
// порядке → одна и та же физическая область бассейна получала другой
// числовой label → heatmap красил её другим цветом, хотя разбиение на
// кластеры (границы бассейнов) оставалось верным и не менялось.
// Фикс: atomicMin вместо голой записи — детерминированно выбираем
// наименьший idx среди подходящих. Sentinel -1 (бит-паттерн 0xFFFFFFFF)
// численно равен UINT_MAX, поэтому конвенция "res == -1 => не найдено"
// переживает unsigned-перетолкование без изменений на host-стороне.
#if !defined(UCUDA_PRUNE_KERNELS) || defined(UCUDA_KEEP_CUDA_dbscan_kernel)
__global__ void CUDA_dbscan_kernel(numb* data, numb* intervals, int* labels,
	const int amountOfData, const numb eps, int amountOfClusters,
	int* amountOfNeighbors, int* neighbors, int idxCurPoint, int* helpfulArray)
{
	int idx = threadIdx.x + blockIdx.x * blockDim.x;		// Вычисляем текущий индекс потока
	if (idx >= amountOfData)								// Если индекс больше - выпиливаемся из потока
		return;

	//if (idx == 0 && labels[idxCurPoint] == 0)					// Если у idxCurPoint точки нет еще кластера - выдаём его (обычно для первой точки в кластере)
	//	labels[idxCurPoint] = atomicAdd(amountOfClusters, 1);

	labels[idxCurPoint] = amountOfClusters;

	if (labels[idx] != 0)									// У точки уже есть кластер - выпиливаемся из потока
		return;

	if (idx == idxCurPoint)									// Если рассматриваем текущую точку - выпиливаемся из потока
		return;

	// Если расстояние между рассматрвиаемой точкой idx и текущей точкой idxCurPoint <= eps - выдаём точке кластер

	// helpfulArray — REGIME_* (configCUDA.h). Unbound-точки кластера не образуют.
	if (helpfulArray[idxCurPoint] == REGIME_UNBOUND) {
		labels[idxCurPoint] = 0;
		return;
	}

	// Сравниваем КВАДРАТ расстояния с квадратом порога — тот же критерий без FP64-sqrt
	// (см. distance2 выше). Порог нестрогий, каким и был: <= , а не <.
	//
	// Координаты текущей точки одинаковы для ВСЕХ потоков запуска, но в прежней записи
	// каждая читалась дважды — выражение (a-b)*(a-b) раскрывалось в четыре загрузки из
	// глобальной памяти вместо двух. Ядро запускается на всю сетку на каждом шаге обхода,
	// и оно памятью и ограничено, так что лишние загрузки тут дороже самого корня.
	const numb curX = data[idxCurPoint];
	const numb curY = intervals[idxCurPoint];
	if (distance2(curX, curY, data[idx], intervals[idx]) <= eps * eps)
	{
		labels[idx] = labels[idxCurPoint];						// Даем точке кластер. Предполагаем, что у idxCurPoint не может не быть кластера
		neighbors[atomicAdd(amountOfNeighbors, 1)] = idx;		// Фиксируем индекс найденного соседа - его ждет та же участь
	}
}
#endif

#if !defined(UCUDA_PRUNE_KERNELS) || defined(UCUDA_KEEP_CUDA_dbscan_search_clear_points_kernel)
__global__ void CUDA_dbscan_search_clear_points_kernel(numb* data, numb* intervals, int* helpfulArray, int* labels,
	const int amountOfData, int* res)
{
	int idx = threadIdx.x + blockIdx.x * blockDim.x;		// Вычисляем текущий индекс потока
	if (idx >= amountOfData)								// Если индекс больше - выпиливаемся из потока
		return;

	if (labels[idx] == 0 && helpfulArray[idx] == REGIME_OSCILLATION)
	{
		atomicMin((unsigned int*)res, (unsigned int)idx);	// детерминированный выбор seed'а, см. комментарий над CUDA_dbscan_kernel
		return;
	}
}
#endif

#if !defined(UCUDA_PRUNE_KERNELS) || defined(UCUDA_KEEP_CUDA_dbscan_search_fixed_points_kernel)
__global__ void CUDA_dbscan_search_fixed_points_kernel(numb* data, numb* intervals, int* helpfulArray, int* labels,
	const int amountOfData, int* res)
{
	int idx = threadIdx.x + blockIdx.x * blockDim.x;		// Вычисляем текущий индекс потока
	if (idx >= amountOfData)								// Если индекс больше - выпиливаемся из потока
		return;

	if (helpfulArray[idx] == REGIME_FIXED_POINT && labels[idx] == 0)
	{
		atomicMin((unsigned int*)res, (unsigned int)idx);	// детерминированный выбор seed'а, см. комментарий над CUDA_dbscan_kernel
		return;
	}
}
#endif

#if !defined(UCUDA_PRUNE_KERNELS) || defined(UCUDA_KEEP_CUDA_dbscan_search_unbound_points_kernel)
__global__ void CUDA_dbscan_search_unbound_points_kernel(numb* data, numb* intervals, int* helpfulArray, int* labels,
	const int amountOfData, int* res)
{
	int idx = threadIdx.x + blockIdx.x * blockDim.x;		// Вычисляем текущий индекс потока
	if (idx >= amountOfData)								// Если индекс больше - выпиливаемся из потока
		return;

	if (helpfulArray[idx] == REGIME_UNBOUND && labels[idx] == 0)
	{
		atomicMin((unsigned int*)res, (unsigned int)idx);	// детерминированный выбор seed'а, см. комментарий над CUDA_dbscan_kernel
		return;
	}
}
#endif

// FastSynchro kernels — теперь ВНУТРИ NVRTC-окна
// Раньше эта группа была спрятана под `#ifndef __CUDACC_RTC__`, но U-CUDA
// run_fastsync (Release-режим через NVRTC) их подгружает по lowered-имени
// (cuModuleGetFunction → "named symbol not found" иначе). NonLinAnal
// (Debug-build) тоже компилирует их через обычный nvcc-путь — пути совместимы.

#if !defined(UCUDA_PRUNE_KERNELS) || defined(UCUDA_KEEP_calculateDiscreteModelforFastSynchroCUDA)
__global__ void calculateDiscreteModelforFastSynchroCUDA(
	const int		nPts,
	const int		nPtsLimiter,
	const int		sizeOfBlock,
	const numb		h,
	const numb*		initialConditionsSlave,
	const int		amountOfInitialConditions,
	const numb*		values,
	const numb*		k_forward,
	const numb*		k_backward,
	const int		iterOfSynchr,
	const int		amountOfValues,
	const int		amountOfNTPoints,
	const numb		maxValue,
	numb*			timedomain,
	numb*			output,
	const int		preScaller,
	const int		icRandomOffset,
	const numb		icEps,
	const unsigned long long icSeed,
	const int		gsWarmup,
	const volatile int* cancelFlag,
	int* progressCounter)
{

	// Вычисляем индекс потока, в котором находимся в даный момент
	// Тиков здесь нет: на поток приходится один вызов, делить его нечем.
	// Отмена проверяется один раз на входе — для случая, когда флаг
	// подняли пока ядро стояло в очереди за предыдущим.
	if (cancelFlag != nullptr && *cancelFlag != 0) return;
	int idx = threadIdx.x + blockIdx.x * blockDim.x;
	if (idx >= nPtsLimiter)		// Если существует поток с большим индексом, чем требуется - сразу завершаем его
		return;

	// Прогоняем систему amountOfPointsForSkip раз ( для отработки transientTime )
		//numb Xs[3] = { initialConditions[0] , initialConditions[1], initialConditions[2] };

	output[idx] = loopCalculateDiscreteModelForFastSynchro(
		initialConditionsSlave,//numb* Xs,
		values,//const numb* values,
		h, //const numb h,
		k_forward,//const numb* K_Forward,
		k_backward,//const numb* K_Backward,
		iterOfSynchr,//const numb iterOfSynchr,
		amountOfNTPoints,//const int amountOfIterations,
		amountOfInitialConditions,//const int amountOfX,
		maxValue,//const numb maxValue,
		timedomain,//numb* timedomain,
		amountOfInitialConditions * idx * preScaller,//const int startDataIndex
		icRandomOffset,								 //const int icRandomOffset
		icEps,										 //const numb icEps
		icSeed,										 //const unsigned long long icSeed
		(unsigned long long)idx,					 //const unsigned long long icCell
		gsWarmup									 //const int gsWarmup
	,
		cancelFlag, progressCounter);
	return;
}
#endif

__device__ numb loopCalculateDiscreteModelForFastSynchro(
	const numb* initConditionsSlave,
	const numb* values,
	const numb h,
	const numb* K_Forward,
	const numb* K_Backward,
	const numb iterOfSynchr,
	const int amountOfIterations,
	const int amountOfX,
	const numb maxValue,
	numb* timedomain,
	const int startDataIndex,
	const int icRandomOffset,
	const numb icEps,
	const unsigned long long icSeed,
	const unsigned long long icCell,
	const int gsWarmup,
	const volatile int* cancelFlag,
	int* progressCounter,
	numb* trace)
{
	// trace != nullptr — история ошибки одной точки (fsTraceAttrCUDA): на каждом
	// проходе m пишется ||Xm − Xs|| (переменные fsErrRange) в каждой точке окна,
	// trace[(2m + dir) * amountOfIterations + i], dir 0 — вперёд, 1 — назад, i — индекс
	// точки окна (время i*h). Ранних выходов оценщиков 1 и 3 и Беннеттина тогда нет:
	// проходы те же, что у обычного расчёта, возвращаемое значение не нужно.

	// error_estim 7 — Беннеттин поверх того же цикла вперёд-назад; окно мастера
	// залито заранее (fillFSMasterTrajectory). Только unidirectional — см.
	// комментарий у fsBenettinCycleExponent.
	if (error_estim == 7 && trace == nullptr) {
		if (type_of_synch != 0)
			return fsDivergedError();
		return fsBenettinCycleExponent(timedomain + startDataIndex, values, h, amountOfIterations,
			amountOfX, maxValue, (int)iterOfSynchr, K_Forward, K_Backward, icEps, gsWarmup);
	}

	//numb* norm_error = new numb[(amountOfIterations - 0)];
	//numb* Xm = new numb[amountOfX];
	//numb* X_prev = new numb[amountOfX];
	//numb* Xs = new numb[amountOfX];
	//numb* K_local = new numb[amountOfX];
	numb Xm[AMOUNTOFX];
	numb X_prev[AMOUNTOFX];
	numb Xs[AMOUNTOFX];
	numb K_local[FS_KLEN];
	FsPid pidS, pidM;        // состояние ПИД слейва и (при bidir) мастера

	numb rms_error = 0;
	//numb err0 = 0;
	//numb err1 = 0;

	// icRandomOffset == 0 — legacy: слейв стартует из фиксированных НУ, одних
	// и тех же для всех потоков.
	// icRandomOffset == 1 — слейв стартует от точки мастера в НАЧАЛЕ окна этого
	// потока (timedomain[startDataIndex] — она уже на аттракторе, транзиент
	// отработал fillFSMasterTrajectory) со случайным отступом в кубе
	// [-eps, +eps] по каждой координате. Счётчик ГПСЧ — idx потока, так что
	// отступ свой в каждой точке траектории и воспроизводим по seed'у.
	for (int j = 0; j < amountOfX; ++j) {
		if (type_of_synch == 1) // bidirectional sycnhro
			Xm[j] = timedomain[startDataIndex + j];

		Xs[j] = icRandomOffset
			? timedomain[startDataIndex + j] + icEps * fsRandSymmetric(icSeed, icCell, j)
			: initConditionsSlave[j];
	}

	// error_estim 4/5 — сжатие ошибки за проходы синхронизации:
	//   err_start — ‖Xm(t0) − Xs(t0)‖ в начале окна ДО синхронизации;
	//   err_stop  — ‖Xm(t0) − Xs(t0)‖ в ТОЙ ЖЕ точке после iterOfSynchr проходов
	//               вперёд-назад (последовательность кончается обратным проходом,
	//               лишнего прямого в конце нет);
	//   4 → err_stop / err_start, 5 → log10(err_stop / err_start).
	// В отличие от оценщиков 0..3 последний обратный проход идёт в зачёт: именно
	// он возвращает slave в начало окна, где и сравниваем.
	//
	// Мастер в t0 — timedomain[startDataIndex] при любом type_of_synch: при bidir
	// Xm ровно оттуда и проинициализирован парой строк выше.
	// Ошибка по всем переменным или по одной (g_fsErrVar, fsErrRange).
	int fsELo, fsEHi;
	fsErrRange(amountOfX, fsELo, fsEHi);
	numb err_start = 0;
	if (error_estim == 4 || error_estim == 5 || error_estim == 6) {
		for (int j = fsELo; j < fsEHi; ++j) {
			numb e = timedomain[startDataIndex + j] - Xs[j];
			err_start += e * e;
		}
		err_start = sqrt(err_start);
	}

	// Ускорение Андерсона (FS_anderson_m > 0, unidir) — см. FsAnderson в fastsync.cuh.
	FsAnderson aa;
	if (FS_AA_ON) fsAaInit(aa);

	for (int m = 0; m < iterOfSynchr; ++m) {
		// Тик — цикл синхронизации, а не шаг интегрирования: время живёт
		// именно в проходах вперёд-назад, а не в заполнении окна.
		if (cancelFlag != nullptr && *cancelFlag != 0) return fsDivergedError();
		if (progressCounter != nullptr) atomicAdd(progressCounter, 1);

		if (FS_AA_ON) fsAaBeginCycle(aa, Xs, amountOfX);

		fsLoadGains(K_local, K_Forward, amountOfX);
		if (FS_PID_ON) { fsPidReset(pidS); fsPidReset(pidM); }

		// Глобальный цикл, который производит вычисления заданные amountOfIterations раз
		for (int i = 0; i < amountOfIterations - 1; ++i)
		{
			if (type_of_synch == 0) {
				for (int j = 0; j < amountOfX; ++j)
					Xm[j] = timedomain[startDataIndex + i * amountOfX + j];
			}
			if (trace != nullptr)
				trace[(size_t)(2 * m) * amountOfIterations + i] = fsErrNorm(Xm, Xs, fsELo, fsEHi);

			if (error_estim == 0) {
				if (m == iterOfSynchr - 1) {
					for (int j = fsELo; j < fsEHi; ++j)
						rms_error = rms_error + (Xm[j] - Xs[j]) * (Xm[j] - Xs[j]);
				}
			}
			else if (error_estim == 1) {			
				if (i == amountOfIterations - 2) {
					rms_error = 0;
					for (int j = fsELo; j < fsEHi; ++j)
						rms_error = rms_error + (Xm[j] - Xs[j]) * (Xm[j] - Xs[j]);
				}
			}
			else if (error_estim == 2) {
				if (m == iterOfSynchr - 1 && i == amountOfIterations - 2) {
					rms_error = 0;
					for (int j = fsELo; j < fsEHi; ++j)
						rms_error = rms_error + (Xm[j] - Xs[j]) * (Xm[j] - Xs[j]);
				}
			}
			else if (error_estim == 3) {
				rms_error = 0;
				for (int j = fsELo; j < fsEHi; ++j)
					rms_error = rms_error + (Xm[j] - Xs[j]) * (Xm[j] - Xs[j]);
				rms_error = (sqrt(rms_error));
				if (rms_error <= FS_error_trs && trace == nullptr) {
					return (numb)(i + 1)*h;
				}

			}

			if (type_of_synch == 1) { // bidirectional sycnhro
				for (int j = 0; j < amountOfX; ++j) {
					X_prev[j] = Xs[j];
				}
			}

			fsCouple(Xs, Xm, K_local, values, h, 1, pidS);

			if (type_of_synch == 1) { // bidirectional sycnhro
				fsCouple(Xm, X_prev, K_local, values, h, 1, pidM);
			}

		}

		if (trace != nullptr) {
			const numb* Mend = (type_of_synch == 0)
				? timedomain + startDataIndex + (amountOfIterations - 1) * amountOfX : Xm;
			trace[(size_t)(2 * m) * amountOfIterations + amountOfIterations - 1] = fsErrNorm(Mend, Xs, fsELo, fsEHi);
		}

		if (error_estim == 1) {
			rms_error = (sqrt(rms_error));
			if ( rms_error <= FS_error_trs && trace == nullptr ) {
				//delete[] Xm;
				//delete[] Xs;
				//delete[] X_prev;
				//delete[] K_local;
				//delete[] norm_error;

				return (numb)(m + 1);
			}
			else
				rms_error = 0;
		}

		fsLoadGains(K_local, K_Backward, amountOfX);
		if (FS_PID_ON) { fsPidReset(pidS); fsPidReset(pidM); }

		for (int i = amountOfIterations - 1; i > 0; --i)
		{
			if (type_of_synch == 0) {
				for (int j = 0; j < amountOfX; ++j)
					Xm[j] = timedomain[startDataIndex + i * amountOfX + j];
			}
			if (trace != nullptr)
				trace[(size_t)(2 * m + 1) * amountOfIterations + i] = fsErrNorm(Xm, Xs, fsELo, fsEHi);

			if (type_of_synch == 1) { // bidirectional sycnhro
				for (int j = 0; j < amountOfX; ++j) {
					X_prev[j] = Xs[j];
				}
			}

			fsCouple(Xs, Xm, K_local, values, h, 0, pidS);

			if (type_of_synch == 1) { // bidirectional sycnhro
				fsCouple(Xm, X_prev, K_local, values, h, 0, pidM);
			}

		}

		if (trace != nullptr) {
			const numb* Mbeg = (type_of_synch == 0) ? timedomain + startDataIndex : Xm;
			trace[(size_t)(2 * m + 1) * amountOfIterations] = fsErrNorm(Mbeg, Xs, fsELo, fsEHi);
		}

		// Xs = G(x_k) -> x_{k+1}: смешивание Андерсона или откат после разлёта.
		// Обычный разлёт здесь, как и без ускорения, не обрывает расчёт: NaN
		// доходит до оценщика и даёт насыщенное значение.
		if (FS_AA_ON)
			fsAaEndCycle(aa, Xs, amountOfX, maxValue, m == (int)iterOfSynchr - 1);
	}

	//for (int j = 0; j < amountOfIterations - 1; ++j) {
	//	rms_error = rms_error + norm_error[j];
	//}

	// err_stop — та же стартовая точка окна, но после всех проходов.
	// Опорная точка мастера: при unidir мастер задан заранее и не менялся
	// (timedomain[startDataIndex]); при bidir он тоже интегрировался и последним
	// обратным проходом вернулся в начало окна — берём текущий Xm.
	//
	// Деление на ноль НЕ глушим: err_start == 0 (slave стартовал ровно из точки
	// мастера) даёт inf либо NaN, и это честное «не измерено», а не нулевая
	// ошибка. Хост выбрасывает non-finite из min/max, такие точки не попадают
	// в автошкалу.
	if (error_estim == 4 || error_estim == 5 || error_estim == 6) {
		numb err_stop = 0;
		for (int j = fsELo; j < fsEHi; ++j) {
			numb e = (type_of_synch == 1 ? Xm[j] : timedomain[startDataIndex + j]) - Xs[j];
			err_stop += e * e;
		}
		err_stop = sqrt(err_stop);
		const numb ratio = err_stop / err_start;
		if (error_estim == 4)
			return ratio;
		const numb lg = log10(ratio);
		// 6 — та же величина, делённая на число циклов: log10(ratio) растёт как
		// m*log10 ρ, и только после деления на m получается скорость ЗА ЦИКЛ,
		// сравнимая с log10 ρ из линеаризованного расчёта.
		return (error_estim == 5) ? lg : lg / (numb)iterOfSynchr;
	}

	if (error_estim == 0)
		rms_error = sqrt(rms_error / (numb)(amountOfIterations - 1));

	if (error_estim == 2)
		rms_error = sqrt(rms_error);

	if (rms_error <= (numb)FS_error_trs)   // FS_error_trs из шаблона — литерал double
		rms_error = log10((numb)FS_error_trs);
	else
		rms_error = log10(rms_error);

	if (isinf(rms_error) || isnan(rms_error) || rms_error >= 3)
		rms_error = 3;

	//delete[] Xm;
	//delete[] Xs;
	//delete[] X_prev;
	//delete[] K_local;
	//delete[] norm_error;

	if (error_estim == 0)
		return rms_error;
	if (error_estim == 1)
		return (numb)iterOfSynchr;
	if (error_estim == 2)
		return rms_error;
	if (error_estim == 3)
		return (numb)amountOfIterations*h;
	return (numb)nan("");   // недостижимо: все error_estim разобраны выше
}
// (Закрытие NVRTC-guard'а, который ранее окружал FS-kernels, удалено —
// теперь они видимы как обычные символы и для NVRTC, и для nvcc.)

#ifdef UCUDA_PRUNE_KERNELS
// Держатель отсечённой монолитной сборки (см. nvrtc_prune_kernels в parametric_engine.cpp и блок перед
// первым ядром). pow не встраивается, и NVVM подстраивает его под все вызовы: у продолжений их основание
// всегда 10, и без других ядер __internal_accurate_pow специализировался на константе. Здесь pow зовётся
// с аргументами из параметров, как в полной сборке. Ядро не запускается.
__global__ void ucudaPruneKeeper(numb* out, const numb a, const numb b)
{
	out[0] = pow(a, b);
}
#endif
