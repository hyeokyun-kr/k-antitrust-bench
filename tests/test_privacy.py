import pytest

from kab import privacy


def test_finds_name_with_title():
    assert privacy.find_person_names('홍길동 부장은 회의에') == ['홍길동 부장']


def test_ignores_company_title():
    assert privacy.find_person_names('하메스대표이사') == []
    assert privacy.find_person_names('공영주차장') == []


def test_requires_word_start():
    # a Hangul letter just before the name part ('가나다홍길동 부장'): no match, though '홍길동 부장' alone is one
    assert privacy.find_person_names('홍길동 부장') == ['홍길동 부장']
    assert privacy.find_person_names('가나다홍길동 부장') == []
    assert privacy.find_person_names('공홍길동부장') == []


def test_known_word_before_title_is_skipped():
    # '설립한' is in NOT_NAMES: without it the word would match as a name before '대리'
    assert privacy.NAME_RE.search('설립한대리') is not None
    assert privacy.find_person_names('설립한대리') == []


def test_scan_items_groups_by_decision():
    class It:
        decision_no = 'D1'
        item_id = 'T1-1'
        input = {'facts': '앞 홍길동 부장은 뒤', 'x': ['없음']}
    r = privacy.scan_items([It()])
    assert list(r) == ['D1'] and r['D1'][0]['match'] == '홍길동 부장'


def test_ignores_known_false_positives():
    for t in ('SI사업부 상무로 승진', '강구사업부 부사업부장 겸', '대 부분을 대리점을 통하여',
              '사실상 대리점들만', '이를 공약한 이사장이', '시장구조의 변화가 이사건 행위의',
              '번 입찰)부터는 대리점인'):
        assert privacy.find_person_names(t) == [], t
    assert privacy.find_person_names('김가상 이사의') == ['김가상 이사']


def test_title_needs_boundary():
    for t in ('공정위 대리점', '홍길동 이사회', '홍길동 이사건'):
        assert privacy.find_person_names(t) == [], t
    assert privacy.find_person_names('홍길동 이사장') == ['홍길동 이사장']   # 이사장 is a title of its own


def test_full_title_and_no_space():
    assert privacy.find_person_names('홍길동 대표이사') == ['홍길동 대표이사']
    assert privacy.find_person_names('홍길동부장') == ['홍길동부장']


def test_ignores_road_company_and_document_words():
    for t in ('서울 서초구 방배로\n대표이사', '원기업 대표이사가', '제안서 대리 작성'):
        assert privacy.find_person_names(t) == [], t


def test_company_suffix_only_ends_the_name():
    # '기업' is skipped only as the end of the three-syllable name part ('원기업 대표이사'), not anywhere in a hit
    assert privacy.find_person_names('원기업 대표이사') == []
    assert privacy.find_person_names('기업순 부장은') == ['기업순 부장']


def test_ignores_rules_wording():
    # 과징금고시: '다른 사업자의 권유나 대리로 참여한 경우'
    assert privacy.find_person_names('다른 사업자의 권유나 대리로 참여한 경우') == []


def test_title_before_name():
    assert privacy.person_names('가나상사 대표이사 홍길동, 다라상사 대표이사 김가상') == ['홍길동', '김가상']
    assert privacy.person_names('영업부장 홍길동은 회의에서') == ['홍길동']
    assert privacy.person_names('당시 위원장 홍길동의 발언') == ['홍길동']
    assert privacy.find_person_names('대표이사 홍길동') == ['대표이사 홍길동']


def test_bare_daepyo_both_sides():
    assert privacy.person_names('가나상사 대표 홍길동은') == ['홍길동']
    assert privacy.person_names('홍길동 대표는 회의에') == ['홍길동']
    assert privacy.person_names('홍길동 대표자') == ['홍길동']


def test_daepyo_isa_alternation():
    # '대표이사' is one title: the name after it is found, and '이사로서' after '대표' is not a name
    assert privacy.person_names('대표이사 홍길동') == ['홍길동']
    assert privacy.person_names('대표이사홍길동') == ['홍길동']
    for t in ('대표이사로서 실질적인 권한', '대표이사와의 친분', '대표이사직을 맡도록', '대표이사인 김○○은'):
        assert privacy.person_names(t) == [], t


def test_title_then_name_without_space():
    assert privacy.person_names('부장홍길동은') == ['홍길동']
    assert privacy.person_names('과장홍길동, 차장김가상') == ['홍길동', '김가상']
    # a grammatical ending or particle joined to the title is not a name
    for t in ('부장이었던 김○○', '상무이거나 팀장', '차장하고 주고받은', '부장한테서 연락을'):
        assert privacy.person_names(t) == [], t


def test_title_before_masked_or_common_words_is_not_a_name():
    for t in ('대표이사 김○○', '부장 이△△', '임직원 명단', '대표 ***이', '오송역 주차장 정산소에',
              '노외주차장 이용료', '감사원 조사를', '각 피심인의 담당 임직원 성명, 직위', '이사 이상의'):
        assert privacy.person_names(t) == [], t


def test_wider_titles_after_the_name():
    assert privacy.person_names('홍길동 위원장은') == ['홍길동']
    assert privacy.person_names('홍길동 지점장') == ['홍길동']


def test_title_then_name_across_any_whitespace():
    # a line break or two spaces between the title and the name
    assert privacy.person_names('대표이사  홍길동은 회의에') == ['홍길동']
    assert privacy.person_names('대표이사\n홍길동은 회의에') == ['홍길동']
    assert privacy.person_names('영업부장\t김가상의 발언') == ['김가상']


def test_a_name_that_begins_with_a_common_word_after_a_title():
    # '이하'·'이상' are words after a title ('대표이사 이하 임원'), but '이하은' ends a name, not a particle
    for name in ('이하은', '이상은', '이하이', '이상도'):
        assert privacy.person_names(f'대표이사 {name}, 부장') == [name], name
        assert privacy.person_names(f'대표이사 {name} 등') == [name], name
    for t in ('대표이사 이하 임원', '대표이사 이상 직급', '이사 이상의', '부장 이하의 직원'):
        assert privacy.person_names(t) == [], t


def test_title_then_a_two_or_four_letter_name_joined():
    assert privacy.person_names('부장홍길, 과장') == ['홍길']
    assert privacy.person_names('대표이사남궁길동은 회의에') == ['남궁길동']
    for t in ('대표성을 가진', '대표권한을 행사', '이사회의 결의'):
        assert privacy.person_names(t) == [], t


def test_more_titles_before_a_name():
    assert privacy.person_names('담당자 홍길동은') == ['홍길동']
    assert privacy.person_names('직원 김가상의 진술') == ['김가상']
    assert privacy.person_names('사원 박가람이') == ['박가람']
    assert privacy.person_names('주임 홍길동') == ['홍길동']
    assert privacy.person_names('대리 김철수가') == ['김철수']
    for t in ('담당자 조사', '직원 현황', '직원 기간', '임직원 명단', '대리 투찰', '사원 하여'):
        assert privacy.person_names(t) == [], t


def test_privacy_scan_in_a_public_clone_does_not_write_the_private_folder(tmp_path, monkeypatch):
    from kab import cli, grader, paths, release
    monkeypatch.setattr(paths, 'DATA', tmp_path / 'data')          # an older scan wrote to paths.DATA/release directly
    monkeypatch.setattr(release, 'RELEASE_DATA', tmp_path / 'release')
    monkeypatch.setattr(grader, 'load_items', lambda *a, **k: [])
    with pytest.raises(SystemExit):
        cli.main(['privacy-scan'])
    assert not (tmp_path / 'release').exists() and not (tmp_path / 'data').exists()
    assert cli.main(['privacy-scan', '--out', str(tmp_path / 'scan')]) == 0
    assert sorted(p.name for p in (tmp_path / 'scan').iterdir()) == ['drop_decisions.json', 'privacy_hits.jsonl']
    assert not (tmp_path / 'release').exists()


def test_case_list_column_names_after_a_title_are_not_names():
    # columns of the commission's case list, as the selection code reads them
    for text in ("row.get('대표위반유형')", '{"대표조치유형": "과징금"}'):
        assert privacy.person_names(text) == [], text


def test_words_after_a_title_in_tables_and_lists_are_not_names():
    # shapes the widened finder met in the published development texts; a name in the same place is still found
    for text in ('업무담당자 현황은 <표 3>과 같다', '임직원 현황은 아래와 같다', '임직원 고발 통지서(소갑 제1호증)',
                 '감사원 문답서 제4호', '담당자\n주요기간 근무부서', '지점장\n도쿄***', '광주 상무\n마륵동\n동성사',
                 '그 상무\n한테 전화를 했다', '공동대표여서도 검토'):
        assert privacy.person_names(text) == [], text
    for text, name in (('업무담당자 홍길동은 <표 3>', '홍길동'), ('임직원 김철수가 고발', '김철수'),
                       ('사원 박가람의 문답서', '박가람'), ('담당자\n홍길동 근무부서', '홍길동'),
                       ('지점장\n김가상', '김가상'), ('광주 상무 김철수는', '김철수'), ('그 상무\n홍길동에게', '홍길동'),
                       ('공동대표홍길동은', '홍길동'), ('대표이사 이하은,', '이하은')):
        assert privacy.person_names(text) == [name], text
