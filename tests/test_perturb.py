import json
import random
from datetime import datetime

import pytest

from kab import eval_tasks, grader, item_sets, perturb
from kab.cli import main
from kab.items import Item
from kab.perturb import KINDS, build_set, perturb_item
from kab.sections import squash


@pytest.fixture
def make_item():
    def build(facts='거래 조건을 함께 정했다.', *, task='T1', split='dev',
              respondent='광진선박 주식회사', day='2020-05-20'):
        number = '2099' '-001'
        answer = {'articles': ['19-1-1']}
        if task == 'T2':
            answer = dict(start='2020-03-01', end='2020-04-15',
                          start_basis='합의일', end_basis='실행 종료일')
        return Item(f'{task}-{number}-r01', task, f'의결{number}', day, respondent,
                    dict(facts=facts, respondent=respondent, decision_date=day),
                    answer, {'split': split})

    return build


@pytest.fixture
def make_items(make_item):
    def build():
        facts = 'A산업 주식회사(이하 ‘A’라 한다)와 하늘건설은 세종특별자치시에서 거래했다.'
        return [make_item(facts, respondent='A산업 주식회사'),
                make_item(facts, task='T2', respondent='하늘건설')]

    return build


@pytest.fixture
def force_date_shift(monkeypatch):
    def force(months):
        monkeypatch.setattr('kab.perturb._SHIFTS', (months,))
        return random.Random(0)

    return force


def test_names_replace_everywhere_and_keep_answer(make_item):
    base = make_item('광진선박 주식회사(이하 ‘광진’이라 한다)는 부산광역시 부산항에서 거래했다. 광진\n선박도 입찰했다.')
    changed = perturb_item(base, 'names', random.Random(0))
    assert isinstance(changed, Item)
    assert all(name not in squash(changed.input['facts']) for name in ('광진선박', '광진', '부산'))
    assert changed.answer == base.answer
    assert changed.input['respondent'] != base.input['respondent']
    assert changed.input['respondent'] in changed.input['facts']
    assert changed.item_id == item_sets.derive_id(base.item_id, 'names')


def test_names_skip_when_any_original_name_survives(make_item):
    base = make_item('각주 1) 광 진 선 박은 선적했다.')
    assert perturb_item(base, 'names', random.Random(0)) == 'name_survived'


def test_names_preserve_economic_meaning_of_gyeonggi(make_item):
    base = make_item('경기도, 경기 지역, 경기 남부·북부, 경기·인천에서 조선업 경기가 나빠졌다. 경기 침체도 이어졌다.')
    changed = perturb_item(base, 'names', random.Random(0))
    assert changed.input['facts'] == (
        '산마루도, 산마루 지역, 산마루 남부·북부, 산마루·마온에서 조선업 경기가 나빠졌다. 경기 침체도 이어졌다.')


def test_names_require_region_boundaries_and_keep_firm_names(make_item):
    preserved = '휴대전화, 부산물로, 대구경, 동광주택, 경기킴벌리, 대광주철, 부 산'
    base = make_item(f'{preserved} / 부산광역시에서 광양항과 서울 소재 업체를 만났다.')
    changed = perturb_item(base, 'names', random.Random(0))
    assert changed.input['facts'] == f'{preserved} / 해솔광역시에서 여온포항과 한울 소재 업체를 만났다.'


def test_names_replace_regions_in_institutions_addresses_and_orgs(make_item):
    facts = ('서울지방조달\n청, 서울특별시교육\n청, 인천광역시교육청, 서울 중구 회\n현역, '
             '천안·아산 레미콘제조사협의회, 분당·일산·평촌·동탄·판교, 수도권과 대전권, '
             '여수·광양 항, 옹진군과 단양군, 진안, 창원지사와 창원팀, 제주 서귀포시, 천안권·아산지역레미콘사, 여수지방해양항만청, 은평구내, 종로구청')
    changed = perturb_item(make_item(facts, respondent='아산레미콘 주식회사'), 'names', random.Random(0))
    assert isinstance(changed, Item)
    for region in ('서울', '인천', '중구', '회현', '천안', '아산', '분당', '일산', '평촌',
                   '동탄', '판교', '수도권', '대전권', '여수', '광양', '옹진', '단양', '진안',
                   '창원', '제주', '서귀포', '은평구', '종로구'):
        assert region not in squash(changed.input['facts'])
    assert '레미콘제조사협의회' in changed.input['facts']
    assert changed.input['respondent'].split()[0] not in changed.input['facts']


def test_names_replace_other_respondent_business_and_former_names(make_item):
    head = make_item('광진선박(구 상호: 새벽상선), 새벽상선, 장정산업, 해풍상사, 경기킴벌리. '
                     '●●● 이◀◀ 대표도 계약했다.')
    other = make_item('송○○(경기킴벌리 대표), 경기킴벌리는 상호 변경 전 사업자명인 ‘장정산업’으로 기재한다. '
                      '이◀◀(●●● 대표), 광진선박(舊 해풍상사).',
                      respondent='송○○(경기킴벌리 대표)', task='T3L1')
    third = make_item(respondent='이◀◀(●●● 대표)', task='T3L2')
    third.meta['long'] = True
    built, _ = build_set('names', [head, other, third])
    assert len(built) == 2
    text = squash(' '.join(item.input['facts'] for item in built))
    assert all(name not in text for name in ('새벽상선', '장정산업', '해풍상사', '경기킴벌리', '●●●', '이◀◀'))


@pytest.mark.parametrize('former', ['(구 상호: 해풍상사)', '(舊 해풍상사)', '(변경 전 상호: 해풍상사)',
                                    '은 해풍상사에서 지금의 상호로 변경하였다',
                                    ' 구 상호 해풍상사', '은 ‘해풍상사’에서 미래운수로 상호 변경'])
def test_names_capture_former_company_spellings(make_item, former):
    base = make_item(f'광진선박{former}. 해풍상사는 계약했다.')
    changed = perturb_item(base, 'names', random.Random(0))
    assert isinstance(changed, Item)
    assert '해풍상사' not in changed.input['facts']


def test_names_skip_when_a_region_survives(make_item, monkeypatch):
    monkeypatch.setitem(perturb._REGION_CHANGES,
                        '부산항', '부산항')
    assert perturb_item(make_item('부산항 인근'), 'names', random.Random(0)) == 'region_survived'


def test_names_match_josa_batchim_for_full_name_and_alias(make_item, monkeypatch):
    monkeypatch.setattr('kab.perturb.FICTIONAL_FIRMS', ('가온물류',))
    base = make_item('코리아터그 주식회사(이하 ‘터그선’이라 한다)는 입찰했다. 코리아터그는 터그선과 같다.',
                     respondent='코리아터그 주식회사')
    changed = perturb_item(base, 'names', random.Random(0))
    assert changed.input['respondent'] == '가온물류 주식회사'
    assert changed.input['facts'] == (
        '가온물류 주식회사(이하 ‘가온물류’라 한다)는 입찰했다. 가온물류는 가온물류와 같다.')


@pytest.mark.parametrize('original', ['NYK', '□□', '광진선박'])
@pytest.mark.parametrize(('fake', 'expected'), [
    ('가온해운', '은 이 을 과 으로 이나 이라 이며'),
    ('가온물류', '는 가 를 와 로 나 라 며'),
    ('가온기술', '은 이 을 과 로 이나 이라 이며'),
])
def test_names_adjust_each_particle(make_item, monkeypatch, original, fake, expected):
    monkeypatch.setattr('kab.perturb.FICTIONAL_FIRMS', (fake,))
    variants = ('는 이 를 과 로 이나 라 이며', '은 가 을 와 으로 나 이라 며')
    source = ' / '.join(f'{original}{particle}' for variant in variants for particle in variant.split())
    base = make_item(source, respondent=original)
    changed = perturb_item(base, 'names', random.Random(0))
    assert changed.input['respondent'] == fake
    assert changed.input['facts'] == ' / '.join(f'{fake}{particle}' for particle in expected.split() * 2)


def test_names_keep_words_after_firm_and_fix_particle_chains(make_item, monkeypatch):
    monkeypatch.setattr('kab.perturb.FICTIONAL_FIRMS', ('가온해운',))
    base = make_item('NYK이하, NYK가운데, NYK와도 거래했으며 NYK로부터 통지받았다.', respondent='NYK')
    changed = perturb_item(base, 'names', random.Random(0))
    assert changed.input['facts'] == '가온해운이하, 가온해운가운데, 가온해운과도 거래했으며 가온해운으로부터 통지받았다.'


def test_names_adjust_particles_after_renamed_regions(make_item):
    base = make_item('광주가 사업지이며 서울로 이동했다. 경남과 가까우며 대구라 부른다.')
    changed = perturb_item(base, 'names', random.Random(0))
    assert changed.input['facts'] == '노담이 사업지이며 한울로 이동했다. 해남부와 가까우며 다울이라 부른다.'


@pytest.mark.parametrize(('source', 'expected'), [
    ('2007.7～8', '2007.8～9'),
    ('2018.11월', '2018.12월'),
    ('2018. 11월경', '2018. 12월경'),
    ('2007년\n7월', '2007년\n8월'),
    ('2007\n년 7월', '2007\n년 8월'),
    ('2008년 3～4월', '2008년 4～5월'),
    ('2008년 3, 4월40)', '2008년 4, 5월40)'),
    ('2008년 3월40)', '2008년 4월40)'),
    ('2010.\n3. 24.', '2010.\n4. 24.'),
    ('‘06.5.12', '‘06.6.12'),
    ('´13.6.', '´13.7.'),
    ('ʼ13.6.', 'ʼ13.7.'),
    ('′13.6.', '′13.7.'),
    ('‘2014년 4월\n1일', '‘2014년 5월\n1일'),
    ("\x6006.5월", "\x6006.6월"),
    ('(14.2.13. ~12.5.)', '(14.3.13. ~15.1.5.)'),
    ('(’14.10.2., 11.7, 11.11, 12.30.)', '(’14.11.2., 12.7, 12.11, ’15.1.30.)'),
    ('(2018.9.2.,10.7,11.11)', '(2018.10.2.,11.7,12.11)'),
    ('20년 4월', '20년 5월'),
    ('2017.\n12. 15.', '2018.\n1. 15.'),
])
def test_dates_shift_review_forms(make_item, force_date_shift, source, expected):
    changed = perturb_item(make_item(source), 'dates', force_date_shift(1))
    assert changed.input['facts'] == expected


@pytest.mark.parametrize(('source', 'months', 'expected'), [
    ('2012년 3월말부터 4월초', 1, '2012년 4월말부터 5월초'),
    ('2012년 3월말에서 4월초경', 1, '2012년 4월말에서 5월초경'),
    ('2015. 10월 내지 11월', -2, '2015. 8월 내지 9월'),
    ('2010. 3월말～4월초', 2, '2010. 5월말～6월초'),
    ('2012. 4월부터 6월', 1, '2012. 5월부터 7월'),
    ('2010년 3월 및 11월', 1, '2010년 4월 및 12월'),
    ('2010년 3월경과 5월 중순, 6월 초까지 7월', 1, '2010년 4월경과 6월 중순, 7월 초까지 8월'),
    ('2010년 2월~3월과 4월·5월 및 6월', 1, '2010년 3월~4월과 5월·6월 및 7월'),
    ('2010년 3월과 4월 초와 5월말', 1, '2010년 4월과 5월 초와 6월말'),
    ('2010년 11월말부터 12월초', 1, '2010년 12월말부터 2011년 1월초'),
    ('2010년 11월말부터 12월초, 12. 5.', 1, '2010년 12월말부터 2011년 1월초, 2011. 1. 5.'),
    ('2010. 11. 3.부터 12. 5.까지', 1, '2010. 12. 3.부터 2011. 1. 5.까지'),
    ('2010년 12월말부터 1월초', 1, 'year_unsure'),
    ('2010년 3월부터 4월 31일', 1, 'stale_date'),
])
def test_dates_shift_each_range_endpoint(make_item, force_date_shift, source, months, expected):
    changed = perturb_item(make_item(source), 'dates', force_date_shift(months))
    assert (changed if isinstance(changed, str) else changed.input['facts']) == expected


@pytest.mark.parametrize(('source', 'expected'), [
    ('2010년 7월 공고 8.6. 8.22.\n10.7. 12.9.', '2010년 8월 공고 9.6. 9.22.\n11.7. 2011. 1.9.'),
    ('2010년 2월 통지한 3. 5. 투찰 마감일', '2010년 3월 통지한 4. 5. 투찰 마감일'),
    ('2010년 2월 통지한 3. 5. 회의', '2010년 3월 통지한 4. 5. 회의'),
    ('8.6. 8.22. 10.7. 12.9.', 'stale_date'),
    ('3. 5. 투찰 마감일', 'stale_date'),
    ('2010년 2월 공고 3. 5. 4. 31.', 'stale_date'),
    ('<표 1> 일정\nA 항만 8.6. 12.9.\nB 항만 1.22. 3.5.\n* 년도 표시가 없는 것은 2010년의 월, 일을 말한다.',
     '<표 1> 일정\nA 항만 9.6. 2011. 1.9.\nB 항만 2.22. 4.5.\n* 년도 표시가 없는 것은 2010년의 월, 일을 말한다.'),
    ('8.6. 8.22.\n* 년도 표시가 없는 것은 2010년의 월, 일을 말한다.', 'stale_date'),
])
def test_dates_shift_or_skip_unmarked_dotted_dates(make_item, force_date_shift, source, expected):
    changed = perturb_item(make_item(source), 'dates', force_date_shift(1))
    assert (changed if isinstance(changed, str) else changed.input['facts']) == expected


def test_dates_preserve_decimals_article_numbers_and_units(make_item, force_date_shift):
    unchanged = '11.7, 11.11, 12.30 / 제 4. 2. / 7.12% / 8. 2. 배 / 9.3 kg / 10.4. 123원'
    units = '11.7%, 11.11배, 12.30 kg / 수치 0. 11. 7. / 11. 8. 123'
    base = make_item(f'{unchanged}\n\n2018. 5. 1. {units}')
    changed = perturb_item(base, 'dates', force_date_shift(1))
    assert changed.input['facts'] == f'{unchanged}\n\n2018. 6. 1. {units}'


def test_dates_preserve_multipliers_articles_and_outlines(make_item, force_date_shift):
    untouched = '3.5배, 제3.5조, 1. 2. 3. 항목, 1. 2. 항목, 제 1. 2. 3. 4. 소절, Ⅲ. 1. 2. 3. 4.'
    base = make_item(f'2018년 1월 기준 {untouched}')
    changed = perturb_item(base, 'dates', force_date_shift(1))
    assert changed.input['facts'] == f'2018년 2월 기준 {untouched}'


@pytest.mark.parametrize('kind', ['dates', 'all'])
@pytest.mark.parametrize('shape', [
    '2019 · 6 · 10', '’18.9.31.',
    '´13 · 6 · 10', 'ʼ13 · 6 · 10', '′13 · 6 · 10',
    '2012년 3월 말경에서 4월초', '2015. 10월 중순경 내지 11월',
])
def test_dates_reject_unsupported_date_shape(make_item, force_date_shift, kind, shape):
    base = make_item(f'2018. 5. 1.에 계약했고 {shape}에 변경했다.')
    assert perturb_item(base, kind, force_date_shift(1)) == 'stale_date'


@pytest.mark.parametrize('kind', ['dates', 'all'])
@pytest.mark.parametrize('shape', [
    '산불조심기간 전년도 11월 ~ 익년 5월',
    '2 010 년 12 월경',
    '<표 2> 재직기간\n부장 ’12. ∼ 현재',
    '<표 2> 재직기간\n부장 ’1 2. ∼ 현재',
    '2017. ∼ 현재',
    '2017.\n2018. 1. 15.',
    '5~6월에 입찰했다',
    '입찰공고 이후 5월초경에 응찰했다',
])
def test_dates_skip_any_unmoved_month_or_dotted_year(make_item, force_date_shift, kind, shape):
    base = make_item(f'2010년 5월 1일에 공고했다. {shape}')
    assert perturb_item(base, kind, force_date_shift(1)) == 'stale_date'


def test_dates_shift_spaced_year_month_and_leave_periods(make_item, force_date_shift):
    base = make_item('2010 년 12 월경에 공고했다. 6개월간 월 2회, 5월분 비용과 2019년 6월분과 2019.6월분 비용은 별도다.')
    changed = perturb_item(base, 'dates', force_date_shift(1))
    assert changed.input['facts'] == '2011 년 1 월경에 공고했다. 6개월간 월 2회, 5월분 비용과 2019년 6월분과 2019.6월분 비용은 별도다.'


def test_dates_reject_ambiguous_abbreviated_year(make_item, force_date_shift):
    base = make_item('2018. 11. 2. ~ 2. 5.')
    assert perturb_item(base, 'dates', force_date_shift(1)) == 'year_unsure'


def test_dates_reject_old_t2_answer_month_in_other_notation(make_item, force_date_shift):
    base = make_item('2020-03-01에 합의하고 2020-04-15에 종료했다.', task='T2')
    assert perturb_item(base, 'dates', force_date_shift(1)) == 'stale_date'


def test_dates_shift_all_and_move_t2_answer(make_item, force_date_shift):
    base = make_item('2020. 3. 1.과 2020.3.1, 2020년 4월 15일, 2020-04-15, '
                     '’20. 4. 15.과 \'20.4.15., 2020년 3월경, 2020. 4.; 4. 16., 4월 17일', task='T2')
    changed = perturb_item(base, 'dates', force_date_shift(2))
    assert isinstance(changed, Item)
    assert changed.input['facts'] == ('2020. 5. 1.과 2020.5.1, 2020년 6월 15일, 2020-06-15, '
                                      '’20. 6. 15.과 \'20.6.15., 2020년 5월경, 2020. 6.; 6. 16., 6월 17일')
    assert changed.decision_date == changed.input['decision_date'] == '2020-07-20'
    assert changed.answer == dict(base.answer, start='2020-05-01', end='2020-06-15')
    assert changed.meta['perturb'] == dict(kind='dates', shift_months=2, scale=None, names_replaced=0, clamped=0)


@pytest.mark.parametrize('source', ['decision_date', 'start', 'end', 'violation_start', 'violation_end'])
def test_dates_skip_boundary_crossing(make_item, force_date_shift, source):
    base = make_item('2019-03-20에 설립되었다.', task='T2',
                     day='2021-12-20' if source == 'decision_date' else '2020-05-20')
    if source in ('start', 'end'):
        base.answer[source] = '2021-12-20'
    if source.startswith('violation_'):
        base.meta[source] = '2021-12-20'
    assert perturb_item(base, 'dates', force_date_shift(1)) == 'boundary'


def test_dates_allow_incidental_boundary_crossing(make_item, force_date_shift):
    base = make_item('회사는 2021-12-20에 설립되고 2022년 4월에 생산을 시작했다.')
    changed = perturb_item(base, 'dates', force_date_shift(1))
    assert changed.input['facts'] == '회사는 2022-01-20에 설립되고 2022년 5월에 생산을 시작했다.'


@pytest.mark.parametrize(('facts', 'months', 'expected'), [
    ('2020-01-08, 이어 1. 20.', -1, '2019-12-08, 이어 2019. 12. 20.'),
    ('2020-11-08, 이어 12월 20일, 앞서 10월 4일', 1,
     '2020-12-08, 이어 2021년 1월 20일, 앞서 2020년 11월 4일'),
    ('2020-12-08, 앞서 1월 20일', 1, '2021-01-08, 앞서 2020년 2월 20일'),
])
def test_dates_write_year_for_incidental_rollover(make_item, force_date_shift, facts, months, expected):
    changed = perturb_item(make_item(facts), 'dates', force_date_shift(months))
    assert changed.input['facts'] == expected


def test_dates_choose_clean_shift_for_two_month_end_dates(make_item):
    base = make_item('2020. 1. 31.에 계약했고 2020. 3. 31.에 다시 계약했다.')
    changed = perturb_item(base, 'dates', random.Random(2))
    assert changed.input['facts'] == '2020. 3. 31.에 계약했고 2020. 5. 31.에 다시 계약했다.'
    assert changed.meta['perturb']['shift_months'] == 2
    assert changed.meta['perturb']['clamped'] == 0


@pytest.mark.parametrize(('seed', 'months', 'expected'), [
    (0, -2, '2019-11-30, 2020-01-31, 2020-05-31'),
    (1, 2, '2020-03-31, 2020-05-31, 2020-09-30'),
])
def test_dates_fallback_clamps_incidental_dates_only(make_item, seed, months, expected):
    base = make_item('2020-01-31, 2020-03-31, 2020-07-31')
    changed = perturb_item(base, 'dates', random.Random(seed))
    assert changed.input['facts'] == expected
    assert changed.meta['perturb']['shift_months'] == months
    assert changed.meta['perturb']['clamped'] == 1


@pytest.mark.parametrize(('original', 'shifted'), [
    ('2021-12-20', '2021-10-20'),
    ('2022-07-05', '2022-05-05'),
])
def test_dates_try_another_shift_for_incidental_boundary_or_future(make_item, monkeypatch, original, shifted):
    class FixedClock:
        @staticmethod
        def now(tz):
            return datetime(2022, 7, 20, tzinfo=tz)

    monkeypatch.setattr('kab.perturb.datetime', FixedClock)
    base = make_item(f'회사는 {original}에 설립되었다.')
    changed = perturb_item(base, 'dates', random.Random(0))
    assert changed.input['facts'] == f'회사는 {shifted}에 설립되었다.'
    assert changed.meta['perturb']['shift_months'] == -2


@pytest.mark.parametrize('end', ['2020-07-31', '2020-07-30'])
def test_dates_skip_when_t2_answer_or_next_day_evidence_cannot_shift(make_item, force_date_shift, end):
    base = make_item('2020-03-01에 합의했다. 2020-07-31에 실행을 중단했다.', task='T2')
    base.answer.update(end=end, end_basis='실행종료일')
    assert perturb_item(base, 'dates', force_date_shift(2)) == 'invalid_day'


def test_dates_skip_when_yearless_t2_evidence_rolls_over(make_item, force_date_shift):
    base = make_item('2020-11-08에 준비하고 12월 20일에 합의했다. 2021-02-02에 끝났다.', task='T2')
    base.answer.update(start='2020-12-20', end='2021-02-02')
    assert perturb_item(base, 'dates', force_date_shift(1)) == 'year_rollover'


@pytest.mark.parametrize('kind', ['dates', 'all'])
def test_dates_choose_one_shift_from_all_items_of_a_decision(make_item, kind):
    first = make_item('2020. 1. 31.에 1,234백만 원을 지급했다.')
    second = make_item('2020. 3. 31.에 입찰했다.', task='T3L1')
    for items in ([first, second], [second, first]):
        changed, stats = build_set(kind, items)
        assert stats['skipped'] == {}
        assert [item.meta['perturb']['shift_months'] for item in changed] == [2, 2]


def test_dates_fallback_skips_only_item_with_critical_invalid_day(make_item, force_date_shift):
    first = make_item('2020-07-31에 계약했다.')
    second = make_item('2020-03-01에 합의했고 2020-07-31에 종료했다.', task='T2')
    second.answer['end'] = '2020-07-31'
    force_date_shift(2)
    (changed,), stats = build_set('dates', [first, second])
    assert changed.input['facts'] == '2020-09-30에 계약했다.'
    assert changed.meta['perturb']['clamped'] == 1
    assert stats['skipped'] == {'invalid_day': 1}


def test_yearless_dates_use_nearest_preceding_full_date(make_item, force_date_shift):
    base = make_item('2019. 1. 1., 2020년 1월 1일, 1월 29일')
    changed = perturb_item(base, 'dates', force_date_shift(1))
    assert changed.input['facts'] == '2019. 2. 1., 2020년 2월 1일, 2월 29일'


def test_dates_skip_yearless_date_without_anchor(make_item, force_date_shift):
    base = make_item('2월 3일, 2019. 1. 1.')
    assert perturb_item(base, 'dates', force_date_shift(1)) == 'year_unsure'


def test_dates_skip_when_shifted_t2_answer_loses_written_evidence(make_item, force_date_shift):
    base = make_item('2020. 1. 1.에 합의했고 2020. 5. 1.에 실행을 중단했다.', task='T2')
    base.answer.update(start='2020-01-01', end='2020-04-30', end_basis='실행종료일')
    assert perturb_item(base, 'dates', force_date_shift(1)) == 'date_count'


def test_numbers_scale_amounts_not_percent_year_article(make_item, monkeypatch):
    base = make_item('1,234백만 원, 3%, 2019년, 제19조', task='T2')
    rng = random.Random(0)
    monkeypatch.setattr(rng, 'uniform', lambda low, high: 1.2)
    changed = perturb_item(base, 'numbers', rng)
    assert isinstance(changed, Item)
    assert changed.input['facts'] == '1,481백만 원, 3%, 2019년, 제19조'
    assert changed.answer == base.answer


def test_numbers_only_scale_money_and_keep_quantities_and_markers(make_item, monkeypatch):
    base = make_item('1) 2,345.0 kg, 12~20개, 13개사, 1,500톤, 25㎜, 1234천 원, 5쪽, 100분의 3, 2019. 2. 4., 제2021-50호',
                     task='T2')
    rng = random.Random(0)
    monkeypatch.setattr(rng, 'uniform', lambda low, high: 1.2)
    changed = perturb_item(base, 'numbers', rng)
    assert changed.input['facts'] == '1) 2,345.0 kg, 12~20개, 13개사, 1,500톤, 25㎜, 1481천 원, 5쪽, 100분의 3, 2019. 2. 4., 제2021-50호'


def test_numbers_scale_compound_amount_as_one_value(make_item, monkeypatch):
    rng = random.Random(0)
    monkeypatch.setattr(rng, 'uniform', lambda low, high: 1.2)
    changed = perturb_item(make_item('계약금은 3억 5천만 원, 다른 계약은 58억 5천만 원이다.'), 'numbers', rng)
    assert changed.input['facts'] == '계약금은 4.2억 원, 다른 계약은 70.2억 원이다.'


@pytest.mark.parametrize('separator', ['\n\n', '\n<표 2> '])
def test_numbers_scale_money_table_and_prose_consistently(make_item, monkeypatch, separator):
    body = '(단위: 백만 원)\n순번 | 연도 | 금액 | 비율\n1 | 2019 | 1,362 | 5%\n2 | 2020년 | 3,000 | 12%'
    tail = separator + '본문의 1,362백만 원과 수량 134가 있다.'
    rng = random.Random(0)
    monkeypatch.setattr(rng, 'uniform', lambda low, high: 1.2)
    changed = perturb_item(make_item(body + tail), 'numbers', rng)
    assert changed.input['facts'] == body.replace('1,362', '1,634').replace('3,000', '3,600') + tail.replace('1,362', '1,634')


def test_numbers_skip_money_table_without_end(make_item):
    assert perturb_item(make_item('1,362백만 원\n(단위: 백만 원)\n1,362'), 'numbers', random.Random(0)) == 'money_table'


def test_numbers_scale_headerless_money_table_and_keep_ordinals(make_item, monkeypatch):
    rng = random.Random(0)
    monkeypatch.setattr(rng, 'uniform', lambda low, high: 1.2)
    base = make_item('(단위: 원)\n1 2019 1,362 5%\n2 2020 3,333 6%\n\n1,362원')
    changed = perturb_item(base, 'numbers', rng)
    assert changed.input['facts'] == '(단위: 원)\n1 2019 1,634 5%\n2 2020 4,000 6%\n\n1,634원'


def test_numbers_keep_bare_non_money_values_in_labeled_table_columns(make_item, monkeypatch):
    rng = random.Random(0)
    monkeypatch.setattr(rng, 'uniform', lambda low, high: 1.2)
    base = make_item('(단위: 톤, 백만 원, %)\n물량 | 금액 | 비율\n1,500 | 1,362 | 5\n\n1,362백만 원')
    changed = perturb_item(base, 'numbers', rng)
    assert changed.input['facts'] == '(단위: 톤, 백만 원, %)\n물량 | 금액 | 비율\n1,500 | 1,634 | 5\n\n1,634백만 원'


def test_numbers_round_integer_money_cells_and_keep_grouping(make_item, monkeypatch):
    rng = random.Random(0)
    monkeypatch.setattr(rng, 'uniform', lambda low, high: 0.8)
    base = make_item('(단위: 원)\n금액 | 비율\n1,159,655 | 5%\n12 | 4%\n1,159,655원 | 3%\n12.50 | 2%\n\n끝')
    changed = perturb_item(base, 'numbers', rng)
    assert changed.input['facts'] == '(단위: 원)\n금액 | 비율\n927,724 | 5%\n10 | 4%\n927,724원 | 3%\n10.00 | 2%\n\n끝'


def test_numbers_round_integer_prose_money_and_keep_decimal_inputs(make_item, monkeypatch):
    rng = random.Random(0)
    monkeypatch.setattr(rng, 'uniform', lambda low, high: 0.703340378545097)
    base = make_item('1,419,999,900원, 14199999000원, 12~14원, 12.50원')
    changed = perturb_item(base, 'numbers', rng)
    assert changed.input['facts'] == '998,743,267원, 9987432672원, 8~10원, 8.792원'


def test_numbers_round_compound_amount_in_won(make_item, monkeypatch):
    rng = random.Random(0)
    monkeypatch.setattr(rng, 'uniform', lambda low, high: 0.8)
    changed = perturb_item(make_item('기준금액은 10억 1원이다.'), 'numbers', rng)
    assert changed.input['facts'] == '기준금액은 8.00000001억원이다.'


def test_numbers_round_half_won_up(make_item, monkeypatch):
    rng = random.Random(0)
    monkeypatch.setattr(rng, 'uniform', lambda low, high: 0.7)
    changed = perturb_item(make_item('기준금액은 15원이다.'), 'numbers', rng)
    assert changed.input['facts'] == '기준금액은 11원이다.'


@pytest.mark.parametrize('kind', ['names', 'dates', 'numbers', 'all'])
def test_perturb_skips_no_change(make_item, force_date_shift, kind):
    rng = force_date_shift(0) if kind == 'all' else random.Random(0)
    assert perturb_item(make_item(respondent='○○'), kind, rng) == 'no_change'


def test_numbers_set_has_no_t3():
    assert 'T3L1' not in KINDS['numbers']
    assert 'T3L2' not in KINDS['numbers']


def test_all_shares_dates_and_keeps_money_for_every_task(make_item):
    facts = '광진선박은 부산항에서 2019. 6. 25.에 1,234백만 원 상당의 계약을 맺었다.'
    (t1, t3), _ = build_set('all', [make_item(facts), make_item(facts, task='T3L1')])
    first, third = t1.meta['perturb'], t3.meta['perturb']
    assert t1.input['respondent'] == t3.input['respondent']
    assert first['shift_months'] == third['shift_months']
    assert first['scale'] is third['scale'] is None
    assert '1,234백만 원' in t1.input['facts'] and '1,234백만 원' in t3.input['facts']


def test_rerun_keeps_input_identical(make_item):
    base = make_item()
    changed = perturb_item(base, 'rerun', random.Random(0))
    assert isinstance(changed, Item)
    assert changed.input == base.input
    assert changed.answer == base.answer
    assert eval_tasks.prompt(changed, 'A', 'closed') == eval_tasks.prompt(base, 'A', 'closed')


def test_same_decision_same_substitution(make_items):
    items = make_items()
    (first, second), _ = build_set('names', items)
    assert first.input['facts'] == second.input['facts']
    assert 'A' not in first.input['facts']
    assert first.input['respondent'] in second.input['facts']
    assert second.input['respondent'] in first.input['facts']
    assert eval_tasks.prompt(first, 'A', 'closed').cached_prefix == eval_tasks.prompt(second, 'A', 'closed').cached_prefix
    assert build_set('names', list(reversed(items)))[0] == [second, first]


def test_names_avoid_firm_seen_only_by_another_item(make_item):
    first = make_item(respondent='광진선박')
    original_draw, = build_set('names', [first])[0]
    collision = original_draw.input['respondent']
    other = make_item(' '.join(collision), task='T2', respondent=first.respondent)
    (changed, _), _ = build_set('names', [first, other])
    assert changed.input['respondent'] != collision


def test_refuses_test_split(make_item):
    base = make_item(split='test')
    with pytest.raises(ValueError):
        perturb_item(base, 'rerun', random.Random(0))
    with pytest.raises(ValueError):
        build_set('names', [base])


def test_derive_dry_run_counts_only_eligible_dev_items(make_item, monkeypatch, capsys):
    long_item = make_item()
    long_item.meta['long'] = True
    items = [make_item(), long_item, make_item(split='test')]
    monkeypatch.setattr(grader, 'iter_items', lambda: iter(items))

    def unexpected_write(*args):
        pytest.fail('--dry-run must not call write_set')

    monkeypatch.setattr(item_sets, 'write_set', unexpected_write)
    assert main(['derive', 'rerun', '--dry-run']) == 0
    assert 'T1 1/1' in capsys.readouterr().out


def test_derive_dry_run_displays_unknown_skip_reason(monkeypatch, capsys):
    monkeypatch.setattr(grader, 'iter_items', lambda: iter(()))
    monkeypatch.setattr('kab.perturb.build_set',
                        lambda kind, base: ([], dict(original={'T1': 1}, made={'T1': 0}, skipped={'new_reason': 1})))
    assert main(['derive', 'names', '--dry-run']) == 0
    assert 'new_reason 1개' in capsys.readouterr().out


def test_derive_refresh_gold_reads_every_base_item_and_writes_nothing_on_dry_run(make_item, monkeypatch, capsys):
    items = [make_item(), make_item(task='T2', split='test')]
    seen = {}
    monkeypatch.setattr(grader, 'iter_items', lambda **kw: (seen.update(kw), iter(items))[1])
    monkeypatch.setattr(item_sets, 'check_base_counts', lambda base: seen.update(checked=len(base)))
    monkeypatch.setattr(item_sets, 'check_set_counts', lambda name: seen.update(set_checked=name))
    monkeypatch.setattr(item_sets, 'refresh_gold', lambda name, base: (seen.update(name=name, base=base),
                                                                       {'items': 3, 'answer_changed': 1,
                                                                        'meta_changed': 2, 'base_missing': 0})[1])
    assert main(['derive', 'dates', '--refresh-gold']) == 0
    assert seen['name'] == 'dates' and seen['include_excluded'] is True and len(seen['base']) == 2
    assert seen['checked'] == 2 and seen['set_checked'] == 'dates'
    assert '정답 다시 받음 · 문항 3 · 정답 바뀜 1 · meta 바뀜 2 · 원래 문항 없어 뺌 0' in capsys.readouterr().out
    monkeypatch.setattr(item_sets, 'refresh_gold', lambda *a: pytest.fail('--dry-run must not write'))
    assert main(['derive', 'dates', '--refresh-gold', '--dry-run']) == 0
    with pytest.raises(SystemExit):
        main(['derive', 'mem', '--refresh-gold'])


def test_derive_refresh_gold_stops_when_a_base_task_file_is_missing(make_item, monkeypatch, tmp_path):
    # 검토 결과: 원래 과제 파일이 없으면(읽은 T2 0개) 파생 T2를 모두 '원래 문항 없음'으로 지우지 않고 멈춘다.
    base_dir = tmp_path / 'v0'
    base_dir.mkdir()
    (base_dir / 'manifest.json').write_text(json.dumps({'tasks': {'T1': {'items': 1}, 'T2': {'items': 1}}}),
                                            encoding='utf-8')
    monkeypatch.setattr(item_sets, 'ITEMS_DIR', base_dir)
    monkeypatch.setattr(grader, 'iter_items', lambda **kw: iter([make_item()]))
    monkeypatch.setattr(item_sets, 'refresh_gold', lambda *a: pytest.fail('must stop before writing'))
    with pytest.raises(SystemExit, match='T2 1→0'):
        main(['derive', 'rerun', '--refresh-gold'])
    with pytest.raises(SystemExit, match='T2 1→0'):
        main(['derive', 'rerun', '--refresh-gold', '--dry-run'])


@pytest.mark.parametrize('read', ['missing', 'first_line'])
def test_derive_refresh_gold_stops_when_a_derived_task_file_is_unread(make_item, monkeypatch, tmp_path, read):
    # 독립 재검토의 두 재현: 파생 T2 파일만 없는 것으로 보이거나(Path.exists 거짓) 첫 줄만 읽히면, 전에는
    # 종료값 0·쓰기 1회로 T2가 줄었다. 이제 쓰기 전에 멈춘다(--dry-run에서도).
    import io
    from pathlib import Path
    base_dir, derived = tmp_path / 'v0', tmp_path / 'v0_derived'
    base_dir.mkdir()
    monkeypatch.setattr(item_sets, 'ITEMS_DIR', base_dir)
    monkeypatch.setattr(item_sets, 'DERIVED_DIR', derived)
    from dataclasses import replace
    base = [make_item(task=t) for t in ('T1', 'T2')]
    base.append(replace(base[1], item_id=base[1].item_id.replace('r01', 'r02'), respondent='다른 회사'))
    for task in ('T1', 'T2'):
        (base_dir / f'{task}.jsonl').write_text(''.join(json.dumps(vars(b), ensure_ascii=False) + '\n'
                                                       for b in base if b.task == task), encoding='utf-8')
    (base_dir / 'manifest.json').write_text(json.dumps({'tasks': {'T1': {'items': 1}, 'T2': {'items': 2}}}),
                                            encoding='utf-8')
    item_sets.write_set('rerun', [item_sets.derived_item(b, 'rerun', input=b.input, answer=b.answer, record={})
                                  for b in base], {})
    target = derived / 'rerun' / 'T2.jsonl'
    real_iter, real_exists, real_open = grader.iter_items, Path.exists, open
    monkeypatch.setattr(grader, 'iter_items', lambda items_dir=None, **kw: real_iter(items_dir or base_dir, **kw))
    if read == 'missing':
        monkeypatch.setattr(Path, 'exists', lambda self: self != target and real_exists(self))
    else:
        first = target.read_text(encoding='utf-8').splitlines(keepends=True)[0]
        monkeypatch.setattr(grader, 'open', lambda path, *a, **kw: io.StringIO(first) if Path(path) == target
                            else real_open(path, *a, **kw), raising=False)
    writes = []
    monkeypatch.setattr(item_sets, 'write_set', lambda *a, **kw: writes.append(a))
    got = '0' if read == 'missing' else '1'
    for extra in ([], ['--dry-run']):
        with pytest.raises(SystemExit, match=f'T2 2→{got}'):
            main(['derive', 'rerun', '--refresh-gold', *extra])
    assert writes == []
